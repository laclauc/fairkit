import warnings
from numbers import Integral, Real

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.utils._param_validation import HasMethods, Interval, StrOptions

from ._faust_ot import (
    _build_plus_minus_measures,
    _check_binary_groups,
    _compute_cost_matrix_exact,
    _compute_cost_matrix_tv,
    _compute_cost_matrix_w2,
    _compute_delta_from_posteriors,
    _compute_exact_predictions_from_plan,
    _compute_group_priors,
    _compute_tv_predictions_from_plan,
    _compute_w2_predictions_from_plan,
    _empirical_cdf,
    _empirical_quantile,
    _solve_ot_plan,
)
from .base import (
    BaseAwarePostProcessingRegressor,
    BaseUnawarePostProcessingRegressor,
)


def _build_sorted_1d_map(
    h_vals: np.ndarray,
    f_vals: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build a sorted 1D lookup table (h_unique, f_mean) for piecewise 1D maps.

    Duplicate base predictions are averaged so lookup is deterministic.
    """
    h_arr = np.asarray(h_vals, dtype=np.float64).ravel()
    f_arr = np.asarray(f_vals, dtype=np.float64).ravel()
    order = np.argsort(h_arr, kind="mergesort")
    h_sorted = h_arr[order]
    f_sorted = f_arr[order]

    h_unique, idx_start, counts = np.unique(
        h_sorted, return_index=True, return_counts=True
    )
    if h_unique.size == h_sorted.size:
        return h_sorted, f_sorted

    f_sums = np.add.reduceat(f_sorted, idx_start)
    return h_unique, f_sums / counts


def _nearest_1d_lookup(
    h_grid: np.ndarray,
    f_grid: np.ndarray,
    h_query: np.ndarray,
) -> np.ndarray:
    """Evaluate a sorted 1D map at `h_query` via nearest-neighbor lookup."""
    q = np.asarray(h_query, dtype=np.float64)
    n = h_grid.size
    if n == 1:
        return np.full_like(q, float(f_grid[0]), dtype=np.float64)

    idx_right = np.searchsorted(h_grid, q, side="left")
    idx_right = np.clip(idx_right, 0, n - 1)
    idx_left = np.clip(idx_right - 1, 0, n - 1)

    dist_left = np.abs(q - h_grid[idx_left])
    dist_right = np.abs(h_grid[idx_right] - q)
    idx_nearest = np.where(dist_left <= dist_right, idx_left, idx_right)
    return f_grid[idx_nearest]


class FAUSTAware(BaseAwarePostProcessingRegressor):
    """
    FAUST post-processing regressor for the aware setting (FAUST-A).

    Enforces exact or relaxed Demographic Parity (DP) in regression when the
    binary sensitive attribute ``s`` is observed at both training and inference
    time, using the optimal transport characterizations of [FAUST1]_.

    Two fairness penalties are supported:

    - ``penalty="w2"``: Squared Wasserstein-2 penalty (Corollary 1 of
      [FAUST1]_, recovering [CS22]_). Interpolates smoothly between the
      unconstrained base prediction and the exact 1D Wasserstein barycenter
      with weight :math:`\\alpha = \\frac{p^+ p^-}{p^+ p^- + \\lambda}`.
      Does not require ``POT``.
    - ``penalty="tv"``: Total Variation penalty (Corollary 2 of [FAUST1]_).
      Solves the truncated-cost 1D optimal transport problem
      :math:`\\min(\\lambda, p^+ p^- (h_1 - h_2)^2)` to merge pairs below
      threshold while leaving high-cost extremes unchanged. Requires ``POT``
      (``pip install fairkit[ot]``) for finite ``lambda_ > 0``.

    Parameters
    ----------
    model : estimator
        Scikit-learn-compatible regressor implementing ``fit`` and ``predict``.
    penalty : {'w2', 'tv'}, default='w2'
        Fairness discrepancy penalty.
    lambda_ : float or None, default=None
        Fairness penalty strength in ``[0, inf]``.
        - ``None`` or ``np.inf``: exact Demographic Parity (Wasserstein barycenter).
        - ``0.0``: no post-processing (returns unconstrained base predictions).
        - finite positive float: relaxed fairness trade-off.
    sinkhorn_reg : float or None, default=None
        Entropic regularization parameter for Sinkhorn OT (only used when
        ``penalty='tv'`` and ``lambda_`` is finite and positive). If ``None``,
        exact Earth Mover's Distance is used.
    max_iter : int, default=1_000_000
        Maximum iterations passed to the POT solver when solving discrete OT.

    References
    ----------
    .. [FAUST1] Generali Lince, M., Flamary, R., Divol, V., Gaucher, S.,
                & Loiseau, P. (2026). Geometry of Relaxed Fair Regression:
                A Unified Framework for Aware and Unaware Settings.
    .. [CS22] Chzhen, E., & Schreuder, N. (2022). A minimax framework for
              quantifying risk-fairness trade-off in regression. The Annals
              of Statistics, 50(4), 2416-2442.
    """

    _parameter_constraints: dict = {
        **BaseAwarePostProcessingRegressor._parameter_constraints,
        "penalty": [StrOptions({"w2", "tv"})],
        "lambda_": [Interval(Real, 0.0, None, closed="both"), None],
        "sinkhorn_reg": [Interval(Real, 0.0, None, closed="neither"), None],
        "max_iter": [Interval(Integral, 1, None, closed="left")],
    }

    def __init__(
        self,
        model,
        penalty: str = "w2",
        lambda_: float | None = None,
        sinkhorn_reg: float | None = None,
        max_iter: int = 1_000_000,
    ) -> None:
        super().__init__(model=model)
        self.penalty = penalty
        self.lambda_ = lambda_
        self.sinkhorn_reg = sinkhorn_reg
        self.max_iter = max_iter

    def _fit_post_processing(
        self,
        X,
        y: np.ndarray,
        y_pred: np.ndarray,
        s: np.ndarray,
    ) -> None:
        self.groups_ = _check_binary_groups(s)
        self.group_priors_ = _compute_group_priors(s, self.groups_)
        self.sorted_preds_ = {
            g: np.sort(y_pred[s == g].astype(np.float64)) for g in self.groups_
        }
        self.tv_maps_ = None

        # lambda_ == 0 -> unconstrained bypass; exact (None/inf) or W2 -> closed form
        is_zero = self.lambda_ is not None and float(self.lambda_) == 0.0
        is_exact = self.lambda_ is None or np.isinf(self.lambda_)
        if is_zero or is_exact or self.penalty == "w2":
            return

        # Aware TV relaxation (Corollary 2): 1D OT with truncated cost
        g0, g1 = self.groups_[0], self.groups_[1]
        p0, p1 = self.group_priors_[g0], self.group_priors_[g1]

        h0 = y_pred[s == g0].astype(np.float64)
        h1 = y_pred[s == g1].astype(np.float64)

        # In the aware limit, |d+| = 1/p+ and |d-| = 1/p-
        d0 = np.full(h0.size, 1.0 / p0, dtype=np.float64)
        d1 = np.full(h1.size, -1.0 / p1, dtype=np.float64)

        a = np.full(h0.size, 1.0 / h0.size, dtype=np.float64)
        b = np.full(h1.size, 1.0 / h1.size, dtype=np.float64)

        lam = float(self.lambda_)
        C = _compute_cost_matrix_tv(h0, d0, h1, d1, lam=lam)
        pi = _solve_ot_plan(
            a, b, C, sinkhorn_reg=self.sinkhorn_reg, max_iter=self.max_iter
        )
        f0, f1 = _compute_tv_predictions_from_plan(pi, h0, d0, h1, d1, lam=lam)

        self.tv_maps_ = {
            g0: _build_sorted_1d_map(h0, f0),
            g1: _build_sorted_1d_map(h1, f1),
        }

    def _predict_exact_barycenter(
        self,
        y_pred: np.ndarray,
        s: np.ndarray,
    ) -> np.ndarray:
        """Exact 1D Wasserstein barycenter prediction for each group."""
        out = np.empty_like(y_pred, dtype=np.float64)
        weights = [self.group_priors_[g] for g in self.groups_]

        for g in self.groups_:
            mask = s == g
            if not np.any(mask):
                continue
            u = _empirical_cdf(self.sorted_preds_[g], y_pred[mask])
            bary = np.zeros_like(u, dtype=np.float64)
            for w_g2, g2 in zip(weights, self.groups_):
                bary += w_g2 * _empirical_quantile(self.sorted_preds_[g2], u)
            out[mask] = bary
        return out

    def _predict_post_processing(
        self,
        X,
        y_pred: np.ndarray,
        s: np.ndarray,
    ) -> np.ndarray:
        unseen = set(np.unique(s)) - set(self.groups_)
        if unseen:
            raise ValueError(
                f"Unseen sensitive group(s) in predict(): {sorted(unseen)}. "
                f"Expected values in {list(self.groups_)}."
            )

        if self.lambda_ is not None and float(self.lambda_) == 0.0:
            return y_pred.copy()

        if self.penalty == "tv" and self.tv_maps_ is not None:
            out = np.empty_like(y_pred, dtype=np.float64)
            for g in self.groups_:
                mask = s == g
                if not np.any(mask):
                    continue
                h_grid, f_grid = self.tv_maps_[g]
                out[mask] = _nearest_1d_lookup(h_grid, f_grid, y_pred[mask])
            return out

        y_strict = self._predict_exact_barycenter(y_pred, s)
        if self.lambda_ is None or np.isinf(self.lambda_):
            return y_strict

        # Aware W2 geodesic interpolation (Corollary 1)
        p0 = self.group_priors_[self.groups_[0]]
        p1 = self.group_priors_[self.groups_[1]]
        alpha = (p0 * p1) / (p0 * p1 + float(self.lambda_))
        return (1.0 - alpha) * y_strict + alpha * y_pred


class FAUSTUnaware(BaseUnawarePostProcessingRegressor):
    """
    FAUST post-processing regressor for the unaware setting (FAUST-U).

    Enforces exact or relaxed Demographic Parity (DP) in regression when the
    binary sensitive attribute ``s`` is available during training/calibration
    but unavailable at inference time [FAUST1]_.

    During ``fit(X, y, s)``, FAUST-U:

    1. Fits the base regressor :math:`\\hat{\\eta}(X)` and a probabilistic
       sensitive-attribute classifier :math:`\\hat{P}(S \\mid X)`.
    2. Computes the signed density ratio :math:`\\hat{\\Delta}(X)` and builds
       the empirical Jordan decomposition measures :math:`\\mu^+, \\mu^-`.
    3. Solves the 2D optimal transport problem (via ``POT``) under the exact,
       squared Wasserstein-2 (Prop. 1), or Total Variation (Prop. 2) cost to
       obtain fair barycentric pseudo-targets.
    4. Fits a 2D regressor :math:`\\hat{f}_{\\text{fair}}(\\hat{\\eta}, \\hat{\\Delta})`
       for out-of-sample prediction from ``X`` alone.

    Requires ``POT`` (``pip install fairkit[ot]``) whenever ``lambda_ != 0``.

    Notes
    -----
    For ``penalty='w2'``, ``lambda_`` is scale-invariant with respect to the
    units of ``y``. For ``penalty='tv'``, ``lambda_`` scales with the squared
    units of ``y`` (i.e. ``Var(y)``): rescaling ``y`` (for instance to
    ``[-1, 1]``) or choosing ``lambda_`` proportionally to ``Var(y)`` is
    recommended when tuning TV relaxation.

    Parameters
    ----------
    model : estimator
        Scikit-learn-compatible regressor implementing ``fit`` and ``predict``.
    penalty : {'w2', 'tv'}, default='w2'
        Fairness discrepancy penalty.
    lambda_ : float or None, default=None
        Fairness penalty strength in ``[0, inf]``.
        - ``None`` or ``np.inf``: exact Demographic Parity.
        - ``0.0``: no post-processing (returns unconstrained base predictions).
        - finite positive float: relaxed fairness trade-off.
    sensitive_classifier : estimator or None, default=None
        Probabilistic classifier implementing ``fit`` and ``predict_proba``
        to estimate :math:`P(S \\mid X)`. Defaults to
        ``LogisticRegression(max_iter=2000)``.
    fair_regressor : estimator or None, default=None
        Regressor fitted on 2D features ``(eta_hat, delta_hat)`` to produce
        continuous out-of-sample fair predictions. Defaults to
        ``RandomForestRegressor(n_estimators=200, random_state=random_state)``.
    delta_tol : float, default=1e-6
        Threshold below which :math:`|\\hat{\\Delta}(x)|` is treated as zero
        when building :math:`\\mu^+` and :math:`\\mu^-`.
    sinkhorn_reg : float or None, default=None
        Entropic regularization parameter for Sinkhorn OT. If ``None``, exact
        Earth Mover's Distance (``ot.emd``) is used.
    max_iter : int, default=1_000_000
        Maximum iterations passed to the POT solver.
    random_state : int, RandomState instance or None, default=None
        Random seed used by the default ``fair_regressor``.

    References
    ----------
    .. [FAUST1] Generali Lince, M., Flamary, R., Divol, V., Gaucher, S.,
                & Loiseau, P. (2026). Geometry of Relaxed Fair Regression:
                A Unified Framework for Aware and Unaware Settings.
    """

    _parameter_constraints: dict = {
        **BaseUnawarePostProcessingRegressor._parameter_constraints,
        "penalty": [StrOptions({"w2", "tv"})],
        "lambda_": [Interval(Real, 0.0, None, closed="both"), None],
        "sensitive_classifier": [HasMethods(["fit", "predict_proba"]), None],
        "fair_regressor": [HasMethods(["fit", "predict"]), None],
        "delta_tol": [Interval(Real, 0.0, None, closed="left")],
        "sinkhorn_reg": [Interval(Real, 0.0, None, closed="neither"), None],
        "max_iter": [Interval(Integral, 1, None, closed="left")],
        "random_state": ["random_state"],
    }

    def __init__(
        self,
        model,
        penalty: str = "w2",
        lambda_: float | None = None,
        sensitive_classifier=None,
        fair_regressor=None,
        delta_tol: float = 1e-6,
        sinkhorn_reg: float | None = None,
        max_iter: int = 1_000_000,
        random_state=None,
    ) -> None:
        super().__init__(model=model)
        self.penalty = penalty
        self.lambda_ = lambda_
        self.sensitive_classifier = sensitive_classifier
        self.fair_regressor = fair_regressor
        self.delta_tol = delta_tol
        self.sinkhorn_reg = sinkhorn_reg
        self.max_iter = max_iter
        self.random_state = random_state

    def _fit_post_processing(
        self,
        X,
        y: np.ndarray,
        y_pred: np.ndarray,
        s: np.ndarray,
    ) -> None:
        self.groups_ = _check_binary_groups(s)
        self.group_priors_ = _compute_group_priors(s, self.groups_)

        # lambda_ == 0 -> unconstrained bypass
        if self.lambda_ is not None and float(self.lambda_) == 0.0:
            self.sensitive_classifier_ = None
            self.classes_ = self.groups_
            self.fair_regressor_ = None
            self.fairness_active_ = False
            return

        # 1. Fit sensitive-attribute posterior estimator P(S | X)
        clf = (
            LogisticRegression(max_iter=2000)
            if self.sensitive_classifier is None
            else clone(self.sensitive_classifier)
        )
        self.sensitive_classifier_ = clf.fit(X, s)
        self.classes_ = self.sensitive_classifier_.classes_

        # 2. Compute signed density ratio Δ(X) and empirical Jordan measures
        proba = self.sensitive_classifier_.predict_proba(X)
        delta_hat = _compute_delta_from_posteriors(
            proba, self.classes_, self.group_priors_
        )
        measures = _build_plus_minus_measures(
            y_pred, delta_hat, delta_tol=self.delta_tol
        )
        plus_idx = measures["plus_idx"]
        minus_idx = measures["minus_idx"]
        a = measures["a"]
        b = measures["b"]

        if a is None or b is None or plus_idx.size == 0 or minus_idx.size == 0:
            warnings.warn(
                "Could not construct both μ⁺ and μ⁻ (insufficient points with "
                "positive/negative Δ above delta_tol). Falling back to the "
                "unconstrained base regressor.",
                UserWarning,
                stacklevel=2,
            )
            self.fair_regressor_ = None
            self.fairness_active_ = False
            return

        h_plus, d_plus = measures["h_plus"], measures["d_plus"]
        h_minus, d_minus = measures["h_minus"], measures["d_minus"]

        # 3. Solve discrete OT and compute fair barycentric pseudo-targets
        if self.lambda_ is None or np.isinf(self.lambda_):
            C = _compute_cost_matrix_exact(h_plus, d_plus, h_minus, d_minus)
            pi = _solve_ot_plan(
                a, b, C, sinkhorn_reg=self.sinkhorn_reg, max_iter=self.max_iter
            )
            f_plus, f_minus = _compute_exact_predictions_from_plan(
                pi, h_plus, d_plus, h_minus, d_minus
            )
        else:
            lam = float(self.lambda_)
            if self.penalty == "w2":
                C = _compute_cost_matrix_w2(h_plus, d_plus, h_minus, d_minus, lam=lam)
                pi = _solve_ot_plan(
                    a, b, C, sinkhorn_reg=self.sinkhorn_reg, max_iter=self.max_iter
                )
                f_plus, f_minus = _compute_w2_predictions_from_plan(
                    pi, h_plus, d_plus, h_minus, d_minus, lam=lam
                )
            else:
                C = _compute_cost_matrix_tv(h_plus, d_plus, h_minus, d_minus, lam=lam)
                pi = _solve_ot_plan(
                    a, b, C, sinkhorn_reg=self.sinkhorn_reg, max_iter=self.max_iter
                )
                f_plus, f_minus = _compute_tv_predictions_from_plan(
                    pi, h_plus, d_plus, h_minus, d_minus, lam=lam
                )

        f_target = y_pred.astype(np.float64, copy=True)
        f_target[plus_idx] = f_plus
        f_target[minus_idx] = f_minus

        # 4. Fit continuous 2D map (eta_hat, delta_hat) -> f_target
        Z = np.column_stack([y_pred, delta_hat])
        fair_reg = (
            RandomForestRegressor(n_estimators=200, random_state=self.random_state)
            if self.fair_regressor is None
            else clone(self.fair_regressor)
        )
        self.fair_regressor_ = fair_reg.fit(Z, f_target)
        self.fairness_active_ = True

    def _predict_post_processing(
        self,
        X,
        y_pred: np.ndarray,
    ) -> np.ndarray:
        if not self.fairness_active_ or self.fair_regressor_ is None:
            return y_pred.copy()

        proba = self.sensitive_classifier_.predict_proba(X)
        delta_new = _compute_delta_from_posteriors(
            proba, self.classes_, self.group_priors_
        )
        Z_new = np.column_stack([y_pred, delta_new])
        return np.asarray(self.fair_regressor_.predict(Z_new), dtype=np.float64).ravel()
