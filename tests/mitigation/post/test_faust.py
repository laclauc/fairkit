import numpy as np
import pytest
import sklearn
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils._param_validation import InvalidParameterError

from fairkit.mitigation.post import (
    BaseAwarePostProcessingRegressor,
    BaseUnawarePostProcessingRegressor,
    FAUSTAware,
    FAUSTUnaware,
)


def _make_confounded_regression(
    n_samples: int = 300,
    gamma: float = 0.6,
    seed: int = 42,
):
    """Confounded synthetic regression dataset matching FAUST Section F.2."""
    rng = np.random.default_rng(seed)
    s = rng.binomial(1, 0.5, size=n_samples)
    z_s = 2.0 * (s - 0.5)
    x1 = gamma * z_s + np.sqrt(1.0 - gamma**2) * rng.normal(size=n_samples)
    x2 = rng.normal(size=n_samples)
    X = np.column_stack([x1, x2])
    y = 2.0 * x1 - x2 + rng.normal(0.0, 0.5, size=n_samples)
    return X, y, s


def _empirical_w2(y_pred: np.ndarray, s: np.ndarray) -> float:
    """1D Wasserstein-2 distance between prediction distributions of two groups."""
    groups = np.unique(s)
    y0 = np.asarray(y_pred[s == groups[0]], dtype=float)
    y1 = np.asarray(y_pred[s == groups[1]], dtype=float)
    grid = np.linspace(0.0, 1.0, 200)
    q0 = np.quantile(y0, grid)
    q1 = np.quantile(y1, grid)
    return float(np.sqrt(np.mean((q0 - q1) ** 2)))


# ---------------------------------------------------------------------------
# FAUSTAware tests
# ---------------------------------------------------------------------------


class TestFAUSTAware:
    def test_lambda_zero_matches_base_model(self):
        X, y, s = _make_confounded_regression(n_samples=200, seed=0)
        for penalty in ("w2", "tv"):
            est = FAUSTAware(LinearRegression(), penalty=penalty, lambda_=0.0)
            est.fit(X, y, s=s)
            np.testing.assert_allclose(est.predict(X, s=s), est.predict_base(X))

    def test_exact_parity_none_and_inf_match_and_reduce_disparity(self):
        X_tr, y_tr, s_tr = _make_confounded_regression(n_samples=1500, seed=1)
        X_te, _, s_te = _make_confounded_regression(n_samples=1500, seed=2)

        est_none = FAUSTAware(LinearRegression(), penalty="w2", lambda_=None).fit(
            X_tr, y_tr, s=s_tr
        )
        est_inf = FAUSTAware(LinearRegression(), penalty="w2", lambda_=np.inf).fit(
            X_tr, y_tr, s=s_tr
        )

        y_none = est_none.predict(X_te, s=s_te)
        y_inf = est_inf.predict(X_te, s=s_te)
        y_base = est_none.predict_base(X_te)

        np.testing.assert_allclose(y_none, y_inf)
        assert _empirical_w2(y_none, s_te) < 0.2 * _empirical_w2(y_base, s_te)

    def test_w2_matches_corollary_1_interpolation_formula(self):
        X_tr, y_tr, s_tr = _make_confounded_regression(n_samples=250, seed=3)
        X_te, _, s_te = _make_confounded_regression(n_samples=150, seed=4)
        lam = 0.5

        est_exact = FAUSTAware(LinearRegression(), penalty="w2", lambda_=None).fit(
            X_tr, y_tr, s=s_tr
        )
        est_rel = FAUSTAware(LinearRegression(), penalty="w2", lambda_=lam).fit(
            X_tr, y_tr, s=s_tr
        )

        y_base = est_exact.predict_base(X_te)
        y_strict = est_exact.predict(X_te, s=s_te)
        y_rel = est_rel.predict(X_te, s=s_te)

        p0 = est_rel.group_priors_[est_rel.groups_[0]]
        p1 = est_rel.group_priors_[est_rel.groups_[1]]
        alpha = (p0 * p1) / (p0 * p1 + lam)
        expected = (1.0 - alpha) * y_strict + alpha * y_base

        np.testing.assert_allclose(y_rel, expected, rtol=1e-12, atol=1e-12)

    def test_w2_monotonic_tradeoff_across_lambda(self):
        X_tr, y_tr, s_tr = _make_confounded_regression(n_samples=1500, seed=5)
        X_te, _, s_te = _make_confounded_regression(n_samples=1500, seed=6)

        w2_tr, w2_te = [], []
        for lam in (0.0, 0.25, 2.0, np.inf):
            est = FAUSTAware(LinearRegression(), penalty="w2", lambda_=lam).fit(
                X_tr, y_tr, s=s_tr
            )
            w2_tr.append(_empirical_w2(est.predict(X_tr, s=s_tr), s_tr))
            w2_te.append(_empirical_w2(est.predict(X_te, s=s_te), s_te))

        assert w2_tr[0] > w2_tr[1] > w2_tr[2] > w2_tr[3]
        assert w2_te[0] > w2_te[1] > w2_te[2] > w2_te[3]

    def test_tv_reduces_disparity_and_preserves_unmerged_extremes(self):
        X_tr, y_tr, s_tr = _make_confounded_regression(n_samples=200, seed=7)
        X_te, _, s_te = _make_confounded_regression(n_samples=150, seed=8)

        est_small = FAUSTAware(LinearRegression(), penalty="tv", lambda_=0.05).fit(
            X_tr, y_tr, s=s_tr
        )
        est_large = FAUSTAware(LinearRegression(), penalty="tv", lambda_=50.0).fit(
            X_tr, y_tr, s=s_tr
        )

        y_base = est_large.predict_base(X_te)
        y_small = est_small.predict(X_te, s=s_te)
        y_large = est_large.predict(X_te, s=s_te)

        assert _empirical_w2(y_large, s_te) < 0.3 * _empirical_w2(y_base, s_te)
        assert _empirical_w2(y_large, s_te) < _empirical_w2(y_small, s_te)

        # For small TV penalty, some points exceed threshold and stay untouched
        y_tr_base = est_small.predict_base(X_tr)
        y_tr_small = est_small.predict(X_tr, s=s_tr)
        assert np.any(np.isclose(y_tr_small, y_tr_base, atol=1e-10))

    def test_string_sensitive_labels_and_single_group_predict(self):
        X_tr, y_tr, s_num = _make_confounded_regression(n_samples=150, seed=9)
        s_str = np.where(s_num == 1, "group_b", "group_a")

        est = FAUSTAware(LinearRegression(), penalty="w2", lambda_=1.0).fit(
            X_tr, y_tr, s=s_str
        )
        # Predict on a batch containing only one of the two groups
        s_only_a = np.full(10, "group_a")
        preds = est.predict(X_tr[:10], s=s_only_a)
        assert preds.shape == (10,)
        assert np.all(np.isfinite(preds))

    def test_validation_and_errors(self):
        X, y, s = _make_confounded_regression(n_samples=80, seed=10)

        est = FAUSTAware(LinearRegression())
        with pytest.raises(NotFittedError):
            est.predict(X, s=s)

        with pytest.raises(ValueError, match="must be provided to fit"):
            est.fit(X, y)

        with pytest.raises(ValueError, match="exactly 2 sensitive groups"):
            est.fit(X, y, s=np.zeros_like(s))

        with pytest.raises(ValueError, match="exactly 2 sensitive groups"):
            est.fit(X, y, s=np.arange(len(s)) % 3)

        est.fit(X, y, s=s)
        with pytest.raises(ValueError, match="must be provided to predict"):
            est.predict(X)

        with pytest.raises(ValueError, match="Unseen sensitive group"):
            est.predict(X[:5], s=np.array([0, 1, 2, 0, 1]))

        with pytest.raises(InvalidParameterError):
            FAUSTAware(LinearRegression(), penalty="invalid").fit(X, y, s=s)

        with pytest.raises(InvalidParameterError):
            FAUSTAware(LinearRegression(), lambda_=-1.0).fit(X, y, s=s)


# ---------------------------------------------------------------------------
# FAUSTUnaware tests
# ---------------------------------------------------------------------------


class TestFAUSTUnaware:
    def test_lambda_zero_matches_base_model(self):
        X, y, s = _make_confounded_regression(n_samples=150, seed=11)
        for penalty in ("w2", "tv"):
            est = FAUSTUnaware(
                LinearRegression(), penalty=penalty, lambda_=0.0, random_state=0
            ).fit(X, y, s=s)
            np.testing.assert_allclose(est.predict(X), est.predict_base(X))
            assert est.fairness_active_ is False

    def test_exact_parity_reduces_disparity_without_s_at_inference(self):
        X_tr, y_tr, s_tr = _make_confounded_regression(n_samples=250, seed=12)
        X_te, _, s_te = _make_confounded_regression(n_samples=200, seed=13)

        est_none = FAUSTUnaware(
            LinearRegression(), penalty="w2", lambda_=None, random_state=0
        ).fit(X_tr, y_tr, s=s_tr)
        est_inf = FAUSTUnaware(
            LinearRegression(), penalty="w2", lambda_=np.inf, random_state=0
        ).fit(X_tr, y_tr, s=s_tr)

        y_none = est_none.predict(X_te)
        y_inf = est_inf.predict(X_te)
        y_base = est_none.predict_base(X_te)

        assert est_none.fairness_active_ is True
        np.testing.assert_allclose(y_none, y_inf)
        assert _empirical_w2(y_none, s_te) < 0.35 * _empirical_w2(y_base, s_te)

    @pytest.mark.parametrize("penalty,lam", [("w2", 10.0), ("tv", 50.0)])
    def test_relaxed_w2_and_tv_reduce_disparity(self, penalty, lam):
        X_tr, y_tr, s_tr = _make_confounded_regression(n_samples=250, seed=14)
        X_te, _, s_te = _make_confounded_regression(n_samples=200, seed=15)

        est = FAUSTUnaware(
            LinearRegression(), penalty=penalty, lambda_=lam, random_state=0
        ).fit(X_tr, y_tr, s=s_tr)

        y_fair = est.predict(X_te)
        y_base = est.predict_base(X_te)
        assert y_fair.shape == (len(X_te),)
        assert _empirical_w2(y_fair, s_te) < 0.5 * _empirical_w2(y_base, s_te)

    def test_sinkhorn_and_custom_subestimators_are_cloned(self):
        X_tr, y_tr, s_tr = _make_confounded_regression(n_samples=150, seed=16)
        X_te, _, s_te = _make_confounded_regression(n_samples=100, seed=17)

        base_reg = Ridge(alpha=1.0)
        s_clf = LogisticRegression(max_iter=1000)
        fair_reg = KNeighborsRegressor(n_neighbors=10)

        est = FAUSTUnaware(
            model=base_reg,
            penalty="w2",
            lambda_=5.0,
            sensitive_classifier=s_clf,
            fair_regressor=fair_reg,
            sinkhorn_reg=0.1,
        ).fit(X_tr, y_tr, s=s_tr)

        # Original passed instances must remain unfitted
        assert not hasattr(base_reg, "coef_")
        assert not hasattr(s_clf, "coef_")
        assert not hasattr(fair_reg, "_fit_X")

        preds = est.predict(X_te)
        assert preds.shape == (len(X_te),)
        assert _empirical_w2(preds, s_te) < _empirical_w2(est.predict_base(X_te), s_te)

    def test_string_sensitive_labels(self):
        X_tr, y_tr, s_num = _make_confounded_regression(n_samples=150, seed=18)
        s_str = np.where(s_num == 1, "B", "A")

        est = FAUSTUnaware(
            LinearRegression(), penalty="w2", lambda_=5.0, random_state=0
        ).fit(X_tr, y_tr, s=s_str)
        preds = est.predict(X_tr[:20])
        assert preds.shape == (20,)
        assert np.all(np.isfinite(preds))

    def test_degenerate_delta_warns_and_falls_back_to_base(self):
        X, y, s = _make_confounded_regression(n_samples=100, seed=19)
        est = FAUSTUnaware(
            LinearRegression(), penalty="w2", lambda_=1.0, delta_tol=1e6, random_state=0
        )
        with pytest.warns(UserWarning, match="Falling back to the unconstrained"):
            est.fit(X, y, s=s)

        assert est.fairness_active_ is False
        np.testing.assert_allclose(est.predict(X), est.predict_base(X))

    def test_validation_and_errors(self):
        X, y, s = _make_confounded_regression(n_samples=80, seed=20)

        est = FAUSTUnaware(LinearRegression())
        with pytest.raises(NotFittedError):
            est.predict(X)

        with pytest.raises(ValueError, match="must be provided to fit"):
            est.fit(X, y)

        with pytest.raises(ValueError, match="exactly 2 sensitive groups"):
            est.fit(X, y, s=np.arange(len(s)) % 3)

        with pytest.raises(InvalidParameterError):
            FAUSTUnaware(LinearRegression(), penalty="l2").fit(X, y, s=s)

        with pytest.raises(InvalidParameterError):
            FAUSTUnaware(LinearRegression(), delta_tol=-0.1).fit(X, y, s=s)


# ---------------------------------------------------------------------------
# Scikit-learn compatibility (clone, Pipeline, GridSearchCV, Metadata Routing)
# ---------------------------------------------------------------------------


class TestSklearnIntegration:
    def test_inheritance_and_clone_params(self):
        aware = FAUSTAware(Ridge(alpha=2.0), penalty="w2", lambda_=1.5)
        unaware = FAUSTUnaware(Ridge(alpha=3.0), penalty="tv", lambda_=2.5)

        assert isinstance(aware, BaseAwarePostProcessingRegressor)
        assert isinstance(unaware, BaseUnawarePostProcessingRegressor)

        aware_clone = clone(aware)
        aware_clone.set_params(model__alpha=0.5, lambda_=4.0)
        assert aware_clone.get_params()["model__alpha"] == 0.5
        assert aware.get_params()["model__alpha"] == 2.0

        unaware_clone = clone(unaware)
        unaware_clone.set_params(model__alpha=0.25, penalty="w2")
        assert unaware_clone.get_params()["model__alpha"] == 0.25
        assert unaware.get_params()["model__alpha"] == 3.0

    def test_pipeline_aware_with_metadata_routing(self):
        X, y, s = _make_confounded_regression(n_samples=150, seed=21)
        pipe = Pipeline(
            [
                ("scale", StandardScaler()),
                ("model", FAUSTAware(Ridge(alpha=1.0), penalty="w2", lambda_=1.0)),
            ]
        )

        with sklearn.config_context(enable_metadata_routing=True):
            pipe.fit(X, y, s=s)
            preds = pipe.predict(X, s=s)
            score = pipe.score(X, y, s=s)

        assert preds.shape == (len(X),)
        assert np.isfinite(score)

    def test_pipeline_unaware_with_metadata_routing(self):
        X, y, s = _make_confounded_regression(n_samples=150, seed=22)
        pipe = Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "model",
                    FAUSTUnaware(
                        Ridge(alpha=1.0),
                        penalty="w2",
                        lambda_=2.0,
                        fair_regressor=KNeighborsRegressor(n_neighbors=10),
                    ),
                ),
            ]
        )

        with sklearn.config_context(enable_metadata_routing=True):
            pipe.fit(X, y, s=s)
            # Predict and score require only X (no s)
            preds = pipe.predict(X)
            score = pipe.score(X, y)

        assert preds.shape == (len(X),)
        assert np.isfinite(score)

    def test_gridsearchcv_aware_and_unaware(self):
        X, y, s = _make_confounded_regression(n_samples=120, seed=23)

        with sklearn.config_context(enable_metadata_routing=True):
            # Aware: default scoring=None routes `s` to FAUSTAware.score(X, y, s=s)
            cv_aware = GridSearchCV(
                FAUSTAware(Ridge(), penalty="w2", lambda_=1.0),
                param_grid={"model__alpha": [0.1, 10.0], "lambda_": [0.5, 2.0]},
                cv=3,
            )
            cv_aware.fit(X, y, s=s)
            assert cv_aware.best_estimator_.predict(X[:10], s=s[:10]).shape == (10,)

            # Unaware: works with standard built-in sklearn scorers
            cv_unaware = GridSearchCV(
                FAUSTUnaware(
                    Ridge(),
                    penalty="w2",
                    fair_regressor=KNeighborsRegressor(n_neighbors=10),
                ),
                param_grid={"model__alpha": [0.1, 10.0], "lambda_": [0.0, 2.0]},
                scoring="neg_mean_squared_error",
                cv=3,
            )
            cv_unaware.fit(X, y, s=s)
            assert cv_unaware.best_estimator_.predict(X[:10]).shape == (10,)
