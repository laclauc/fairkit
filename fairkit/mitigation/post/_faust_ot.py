"""Optimal transport and empirical distribution utilities for FAUST."""

import numpy as np


def _check_binary_groups(s: np.ndarray) -> np.ndarray:
    """Validate that `s` has exactly 2 distinct groups and return them sorted."""
    s_arr = np.asarray(s).ravel()
    unique = np.unique(s_arr)
    if unique.size != 2:
        raise ValueError(
            f"FAUST currently supports exactly 2 sensitive groups, "
            f"got {unique.size}: {unique}."
        )
    return unique


def _compute_group_priors(s: np.ndarray, groups: np.ndarray) -> dict:
    """Compute empirical group probabilities P(S = g)."""
    s_arr = np.asarray(s).ravel()
    n = float(s_arr.size)
    return {g: float(np.sum(s_arr == g)) / n for g in groups}


def _compute_delta_from_posteriors(
    proba: np.ndarray,
    classes: np.ndarray,
    group_priors: dict,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Compute the signed demographic signal Δ(x) = P(S=c0|x)/p0 - P(S=c1|x)/p1.

    Parameters
    ----------
    proba : np.ndarray of shape (n_samples, 2)
        Posterior probabilities P(S = classes[k] | X).
    classes : np.ndarray of shape (2,)
        Class labels matching the columns of `proba`.
    group_priors : dict
        Empirical group priors {label: P(S = label)}.
    eps : float, default=1e-12
        Numerical stability floor in denominators.

    Returns
    -------
    delta : np.ndarray of shape (n_samples,)
        Estimated signed demogra^phic signals.
    """
    if len(classes) != 2:
        raise ValueError(
            f"Expected exactly 2 classes in sensitive classifier, "
            f"got {len(classes)}: {classes}."
        )
    c0, c1 = classes[0], classes[1]
    p0 = group_priors[c0]
    p1 = group_priors[c1]
    return proba[:, 0] / (p0 + eps) - proba[:, 1] / (p1 + eps)


def _build_plus_minus_measures(
    eta: np.ndarray,
    delta: np.ndarray,
    delta_tol: float = 1e-6,
) -> dict:
    """
    Construct empirical Jordan decomposition measures μ⁺ and μ⁻ from (η, Δ).

    Points with Δ > delta_tol populate μ⁺ with normalized weights proportional
    to Δ; points with Δ < -delta_tol populate μ⁻ with normalized weights
    proportional to -Δ.
    """
    eta = np.asarray(eta, dtype=np.float64).ravel()
    delta = np.asarray(delta, dtype=np.float64).ravel()
    if eta.shape[0] != delta.shape[0]:
        raise ValueError("eta and delta must have the same length.")

    plus_idx = np.where(delta > delta_tol)[0]
    minus_idx = np.where(delta < -delta_tol)[0]

    h_plus = eta[plus_idx]
    d_plus = delta[plus_idx]
    h_minus = eta[minus_idx]
    d_minus = delta[minus_idx]

    w_plus = d_plus
    w_minus = -d_minus
    sum_plus = float(w_plus.sum()) if w_plus.size > 0 else 0.0
    sum_minus = float(w_minus.sum()) if w_minus.size > 0 else 0.0

    if sum_plus <= 0.0 or sum_minus <= 0.0:
        return {
            "plus_idx": plus_idx,
            "minus_idx": minus_idx,
            "h_plus": h_plus,
            "d_plus": d_plus,
            "a": None,
            "h_minus": h_minus,
            "d_minus": d_minus,
            "b": None,
        }

    return {
        "plus_idx": plus_idx,
        "minus_idx": minus_idx,
        "h_plus": h_plus,
        "d_plus": d_plus,
        "a": w_plus / sum_plus,
        "h_minus": h_minus,
        "d_minus": d_minus,
        "b": w_minus / sum_minus,
    }


def _solve_ot_plan(
    a: np.ndarray,
    b: np.ndarray,
    C: np.ndarray,
    sinkhorn_reg: float | None = None,
    max_iter: int = 1_000_000,
) -> np.ndarray:
    """
    Solve the discrete OT problem between marginals (a, b) with cost matrix C.

    Uses exact Earth Mover's Distance (`ot.emd`) when `sinkhorn_reg is None`,
    or entropic regularization (`ot.sinkhorn`) otherwise.
    """
    try:
        import ot
    except ImportError as exc:
        raise ImportError(
            "FAUST with discrete optimal transport requires the POT package. "
            "Install it with: pip install fairkit[ot]"
        ) from exc

    a_arr = np.ascontiguousarray(a, dtype=np.float64)
    b_arr = np.ascontiguousarray(b, dtype=np.float64)
    C_arr = np.ascontiguousarray(C, dtype=np.float64)

    if sinkhorn_reg is None:
        return ot.emd(a_arr, b_arr, C_arr, numItermax=max_iter)
    return ot.sinkhorn(
        a_arr, b_arr, C_arr, reg=float(sinkhorn_reg), numItermax=max_iter
    )


def _barycentric_projection(
    pi: np.ndarray,
    y1: np.ndarray,
    y2: np.ndarray,
    h_plus: np.ndarray,
    h_minus: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute conditional expectations of target matrices (y1, y2) under plan `pi`.

    Divides by the plan marginals `pi.sum(axis=1)` and `pi.sum(axis=0)`
    so outputs remain convex combinations even under Sinkhorn tolerance
    or very small marginal weights; points with zero transported mass fall back
    to their unconstrained predictions.
    """
    row_sums = pi.sum(axis=1)
    col_sums = pi.sum(axis=0)

    f_plus = np.divide(
        (pi * y1).sum(axis=1),
        row_sums,
        out=h_plus.astype(np.float64, copy=True),
        where=row_sums > 0.0,
    )
    f_minus = np.divide(
        (pi * y2).sum(axis=0),
        col_sums,
        out=h_minus.astype(np.float64, copy=True),
        where=col_sums > 0.0,
    )
    return f_plus, f_minus


def _compute_cost_matrix_exact(
    h_plus: np.ndarray,
    d_plus: np.ndarray,
    h_minus: np.ndarray,
    d_minus: np.ndarray,
    eps: float = 1e-12,
) -> np.ndarray:
    """Ground cost for exact DP (λ = ∞): (h1 - h2)^2 / (|d1| + |d2|)."""
    hp = np.asarray(h_plus, dtype=np.float64)[:, None]
    hm = np.asarray(h_minus, dtype=np.float64)[None, :]
    a1 = np.abs(np.asarray(d_plus, dtype=np.float64))[:, None]
    a2 = np.abs(np.asarray(d_minus, dtype=np.float64))[None, :]
    return (hp - hm) ** 2 / (a1 + a2 + eps)


def _compute_exact_predictions_from_plan(
    pi: np.ndarray,
    h_plus: np.ndarray,
    d_plus: np.ndarray,
    h_minus: np.ndarray,
    d_minus: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Barycentric targets for DP (λ = ∞): (|d2|*h1 + |d1|*h2) / (|d1| + |d2|)."""
    hp = np.asarray(h_plus, dtype=np.float64)[:, None]
    hm = np.asarray(h_minus, dtype=np.float64)[None, :]
    a1 = np.abs(np.asarray(d_plus, dtype=np.float64))[:, None]
    a2 = np.abs(np.asarray(d_minus, dtype=np.float64))[None, :]

    denom = a1 + a2
    merged = np.divide(a2 * hp + a1 * hm, denom, out=0.5 * (hp + hm), where=denom > 0.0)
    return _barycentric_projection(pi, merged, merged, h_plus, h_minus)


def _compute_cost_matrix_w2(
    h_plus: np.ndarray,
    d_plus: np.ndarray,
    h_minus: np.ndarray,
    d_minus: np.ndarray,
    lam: float,
    eps: float = 1e-12,
) -> np.ndarray:
    """Ground cost for relaxed W2^2 DP (Prop. 1): [λ / (1 + λ(|d1| + |d2|))] * (h1 - h2)^2."""
    lam = float(lam)
    if lam <= 0.0:
        raise ValueError(f"lam must be > 0 for relaxed W2 cost, got {lam}.")
    hp = np.asarray(h_plus, dtype=np.float64)[:, None]
    hm = np.asarray(h_minus, dtype=np.float64)[None, :]
    a1 = np.abs(np.asarray(d_plus, dtype=np.float64))[:, None]
    a2 = np.abs(np.asarray(d_minus, dtype=np.float64))[None, :]
    return (lam / (1.0 + lam * (a1 + a2) + eps)) * (hp - hm) ** 2


def _compute_w2_predictions_from_plan(
    pi: np.ndarray,
    h_plus: np.ndarray,
    d_plus: np.ndarray,
    h_minus: np.ndarray,
    d_minus: np.ndarray,
    lam: float,
    eps: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray]:
    """Barycentric targets for relaxed W2^2 DP (Prop. 1, Eq. 6)."""
    lam = float(lam)
    if lam <= 0.0:
        raise ValueError(f"lam must be > 0 for relaxed W2 targets, got {lam}.")
    hp = np.asarray(h_plus, dtype=np.float64)[:, None]
    hm = np.asarray(h_minus, dtype=np.float64)[None, :]
    a1 = np.abs(np.asarray(d_plus, dtype=np.float64))[:, None]
    a2 = np.abs(np.asarray(d_minus, dtype=np.float64))[None, :]

    denom = 1.0 + lam * (a1 + a2) + eps
    y1 = ((1.0 + lam * a2) * hp + (lam * a1) * hm) / denom
    y2 = ((lam * a2) * hp + (1.0 + lam * a1) * hm) / denom
    return _barycentric_projection(pi, y1, y2, h_plus, h_minus)


def _compute_cost_matrix_tv(
    h_plus: np.ndarray,
    d_plus: np.ndarray,
    h_minus: np.ndarray,
    d_minus: np.ndarray,
    lam: float,
    eps: float = 1e-12,
) -> np.ndarray:
    """Ground cost for relaxed TV DP (Prop. 2 / Cor. 2): min(λ, (h1 - h2)^2 / (|d1| + |d2|))."""
    lam = float(lam)
    if lam <= 0.0:
        raise ValueError(f"lam must be > 0 for relaxed TV cost, got {lam}.")
    hp = np.asarray(h_plus, dtype=np.float64)[:, None]
    hm = np.asarray(h_minus, dtype=np.float64)[None, :]
    a1 = np.abs(np.asarray(d_plus, dtype=np.float64))[:, None]
    a2 = np.abs(np.asarray(d_minus, dtype=np.float64))[None, :]

    merge_cost = (hp - hm) ** 2 / (a1 + a2 + eps)
    return np.minimum(lam, merge_cost)


def _compute_tv_predictions_from_plan(
    pi: np.ndarray,
    h_plus: np.ndarray,
    d_plus: np.ndarray,
    h_minus: np.ndarray,
    d_minus: np.ndarray,
    lam: float,
    eps: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray]:
    """Barycentric targets for relaxed TV DP (Prop. 2, Eq. 8 / Cor. 2)."""
    lam = float(lam)
    if lam <= 0.0:
        raise ValueError(f"lam must be > 0 for relaxed TV targets, got {lam}.")
    hp = np.asarray(h_plus, dtype=np.float64)[:, None]
    hm = np.asarray(h_minus, dtype=np.float64)[None, :]
    a1 = np.abs(np.asarray(d_plus, dtype=np.float64))[:, None]
    a2 = np.abs(np.asarray(d_minus, dtype=np.float64))[None, :]

    denom = a1 + a2 + eps
    merge_cost = (hp - hm) ** 2 / denom
    merge_mask = merge_cost <= lam

    y_merged = (a2 * hp + a1 * hm) / denom
    y1 = np.where(merge_mask, y_merged, hp)
    y2 = np.where(merge_mask, y_merged, hm)
    return _barycentric_projection(pi, y1, y2, h_plus, h_minus)


def _empirical_cdf(sorted_vals: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Midpoint empirical CDF F(v) = 0.5 * (P(V < v) + P(V <= v))."""
    vals = np.asarray(values, dtype=np.float64)
    n = sorted_vals.size
    if n == 0:
        return np.zeros_like(vals, dtype=np.float64)
    left = np.searchsorted(sorted_vals, vals, side="left")
    right = np.searchsorted(sorted_vals, vals, side="right")
    return 0.5 * (left + right) / float(n)


def _empirical_quantile(sorted_vals: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Empirical quantile function paired with `_empirical_cdf`."""
    u_arr = np.asarray(u, dtype=np.float64)
    n = sorted_vals.size
    if n == 0:
        return np.zeros_like(u_arr, dtype=np.float64)
    if n == 1:
        return np.full_like(u_arr, float(sorted_vals[0]), dtype=np.float64)
    grid = (np.arange(n, dtype=np.float64) + 0.5) / float(n)
    return np.interp(
        u_arr, grid, sorted_vals, left=sorted_vals[0], right=sorted_vals[-1]
    )
