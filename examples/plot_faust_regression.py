# -*- coding: utf-8 -*-
r"""
======================================================
Relaxed Fair Regression with FAUST (Aware and Unaware)
======================================================

This example illustrates post-processing for fair regression under exact and
relaxed Demographic Parity (DP) using :class:`~fairkit.mitigation.post.FAUSTAware`
and :class:`~fairkit.mitigation.post.FAUSTUnaware` [1]_.

We walk through:

1. Enforcing exact DP in the **aware** (sensitive attribute observed at test
   time) and **unaware** (sensitive attribute unavailable at test time) settings.
2. Comparing the **squared Wasserstein-2** (``w2``) and **Total Variation**
   (``tv``) relaxations via individual prediction trajectories.
3. Tracing the **MSE vs. fairness** trade-off across all four FAUST variants.
4. Integrating FAUST inside scikit-learn's ``Pipeline`` and ``GridSearchCV``.

.. [1] Generali Lince, M., Flamary, R., Divol, V., Gaucher, S., & Loiseau, P.
       (2026). Geometry of Relaxed Fair Regression: A Unified Framework for
       Aware and Unaware Settings.
"""

# Author: Marie Generali Lince
#
# License: MIT License
# sphinx_gallery_thumbnail_number = 2

# %%

import matplotlib.pyplot as plt
import numpy as np
import sklearn
from scipy.stats import gaussian_kde
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from fairkit.mitigation.post import FAUSTAware, FAUSTUnaware


# since there is no dataset folder I generated fdata here but ultimately we can remove this
def make_confounded_regression(n_samples=1000, seed=42):
    """2D regression dataset with one confounded feature X1 and one safe feature X2."""
    rng = np.random.default_rng(seed)
    s = rng.binomial(1, 0.5, size=n_samples)
    x1 = np.where(
        s == 1,
        rng.normal(0.6, 1.0, size=n_samples),
        rng.normal(-0.6, 0.6, size=n_samples),
    )
    x2 = rng.normal(0.0, 0.8, size=n_samples)
    X = np.column_stack([x1, x2])
    y = 0.5 * x1 - 0.35 * x2 + rng.normal(0.0, 0.1, size=n_samples)
    return X, y, s


def empirical_w2(y_pred, s):
    """1D Wasserstein-2 distance between predictions of S=0 and S=1."""
    grid = np.linspace(0.0, 1.0, 300)
    q0 = np.quantile(y_pred[s == 0], grid)
    q1 = np.quantile(y_pred[s == 1], grid)
    return float(np.sqrt(np.mean((q0 - q1) ** 2)))


def plot_split_violins(ax, scenarios, s, width=0.35):
    """Draw violins for S=0 (left, orange) and S=1 (right, blue)."""
    all_vals = np.concatenate([vals for _, vals in scenarios])
    y_grid = np.linspace(all_vals.min(), all_vals.max(), 200)

    for pos, (_, vals) in enumerate(scenarios):
        for group, sign, color, label in [
            (0, -1, "#ff7f0e", "S = 0"),
            (1, +1, "#1f77b4", "S = 1"),
        ]:
            kde = gaussian_kde(vals[s == group])
            density = kde(y_grid)
            density = density / density.max() * width
            ax.fill_betweenx(
                y_grid,
                pos,
                pos + sign * density,
                facecolor=color,
                edgecolor="black",
                linewidth=0.5,
                alpha=0.65,
                label=label if pos == 0 else None,
            )

    ax.set_xticks(range(len(scenarios)))
    ax.set_xticklabels([name for name, _ in scenarios])


# %%
# Exact DP: Aware vs. Unaware
# -------------------------------------------
#
# Setting ``lambda_=None`` (equivalent to ``lambda_=np.inf``) enforces exact
# Demographic Parity. :class:`FAUSTAware` uses ``s`` at both fit and predict
# time, while :class:`FAUSTUnaware` uses ``s`` only during ``fit`` and predicts
# from ``X`` alone.

X, y, s = make_confounded_regression(n_samples=1000, seed=42)
X_train, X_test, y_train, y_test, s_train, s_test = train_test_split(
    X, y, s, test_size=0.5, stratify=s, random_state=42
)

fast_rf = RandomForestRegressor(n_estimators=100, min_samples_leaf=5, random_state=0)

faust_aware = FAUSTAware(LinearRegression(), penalty="w2", lambda_=None).fit(
    X_train, y_train, s=s_train
)
faust_unaware = FAUSTUnaware(
    LinearRegression(),
    penalty="w2",
    lambda_=None,
    fair_regressor=fast_rf,
    random_state=0,
).fit(X_train, y_train, s=s_train)

y_erm = faust_aware.predict_base(X_test)
y_aware = faust_aware.predict(X_test, s=s_test)
y_unaware = faust_unaware.predict(X_test)

for name, preds in [("ERM", y_erm), ("FAUST-A", y_aware), ("FAUST-U", y_unaware)]:
    print(
        f"{name:8s} | MSE = {mean_squared_error(y_test, preds):.4f}, "
        f"W2 gap = {empirical_w2(preds, s_test):.4f}"
    )

fig, ax = plt.subplots(figsize=(6, 3.8))
plot_split_violins(
    ax, [("ERM", y_erm), ("FAUST-A", y_aware), ("FAUST-U", y_unaware)], s_test
)
ax.set_ylabel("Prediction")
ax.set_title("Exact DP marginals")
ax.legend(loc="upper right")
ax.grid(True, axis="y", alpha=0.3)
plt.tight_layout()
plt.show()


# %%
# Relaxation Trajectories: W2 vs. TV
# ----------------------------------
#
# As ``lambda_`` increases from ``0`` (unfair) to ``np.inf`` (fair):
#
# - ``penalty="w2"`` shifts all individuals smoothly toward a shared compromise.
# - ``penalty="tv"`` leaves extreme individuals unchanged until a threshold
#   triggers merging.

w2_levels = [("Unfair", 0.0), ("", 0.15), ("", 0.5), ("", 2.0), ("Fair", np.inf)]
tv_levels = [("Unfair", 0.0), ("", 0.12), ("", 0.25), ("", 0.5), ("Fair", np.inf)]

w2_scenarios, tv_scenarios = [], []
for label, lam in w2_levels:
    est = FAUSTUnaware(
        LinearRegression(),
        penalty="w2",
        lambda_=lam,
        fair_regressor=fast_rf,
        random_state=0,
    ).fit(X_train, y_train, s=s_train)
    w2_scenarios.append((label, est.predict(X_test)))

for label, lam in tv_levels:
    est = FAUSTUnaware(
        LinearRegression(),
        penalty="tv",
        lambda_=lam,
        fair_regressor=fast_rf,
        random_state=0,
    ).fit(X_train, y_train, s=s_train)
    tv_scenarios.append((label, est.predict(X_test)))

# Pick 5 evenly spaced quantiles per group to track individual trajectories
traj_idx = np.concatenate(
    [
        np.where(s_test == g)[0][
            np.argsort(y_erm[s_test == g])[np.linspace(15, 230, 5, dtype=int)]
        ]
        for g in (0, 1)
    ]
)

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for ax, scenarios, title in zip(
    axes,
    [w2_scenarios, tv_scenarios],
    ["FAUST-U W2 relaxation", "FAUST-U TV relaxation"],
):
    x_pos = np.arange(len(scenarios))
    for i in traj_idx:
        color = "#1f77b4" if s_test[i] == 1 else "#ff7f0e"
        ax.plot(
            x_pos,
            [vals[i] for _, vals in scenarios],
            color=color,
            alpha=0.55,
            lw=1.0,
            zorder=1,
        )
    plot_split_violins(ax, scenarios, s_test, width=0.28)
    ax.set_title(title)
    ax.grid(True, axis="y", alpha=0.25)

    ax.annotate(
        "",
        xy=(len(scenarios) - 1.6, -0.065),
        xytext=(0.6, -0.065),
        xycoords=ax.get_xaxis_transform(),
        textcoords=ax.get_xaxis_transform(),
        arrowprops=dict(arrowstyle="->", color="tab:green", lw=1.8),
        annotation_clip=False,
    )
    ax.set_xlabel(r"Increasing $\lambda$", color="tab:green", labelpad=6)

axes[0].set_ylabel("Prediction")
axes[1].legend(loc="upper right")
plt.tight_layout()
plt.show()


# %%
# Accuracy–Fairness Pareto Frontier
# ---------------------------------
#
# Sweeping ``lambda_`` from ``0`` to ``np.inf`` traces the MSE vs. Wasserstein-2
# disparity trade-off for all four FAUST variants. Stars mark exact DP
# (``lambda_=np.inf``).

lam_grid_w2 = [0.0, 0.05, 0.15, 0.35, 0.8, 2.0, 8.0, np.inf]
lam_grid_tv = [0.0, 0.03, 0.06, 0.10, 0.16, 0.25, 0.40, 0.70, 1.2, np.inf]

configs = [
    ("FAUST-A W2", FAUSTAware, "w2", lam_grid_w2, "tab:green"),
    ("FAUST-A TV", FAUSTAware, "tv", lam_grid_tv, "tab:orange"),
    ("FAUST-U W2", FAUSTUnaware, "w2", lam_grid_w2, "tab:blue"),
    ("FAUST-U TV", FAUSTUnaware, "tv", lam_grid_tv, "tab:red"),
]

fig, ax = plt.subplots(figsize=(7, 4.5))
for label, cls, penalty, grid, color in configs:
    w2_vals, mse_vals = [], []
    for lam in grid:
        kwargs = dict(model=LinearRegression(), penalty=penalty, lambda_=lam)
        if cls is FAUSTUnaware:
            kwargs["fair_regressor"] = fast_rf
            kwargs["random_state"] = 0
        est = cls(**kwargs).fit(X_train, y_train, s=s_train)
        preds = (
            est.predict(X_test, s=s_test) if cls is FAUSTAware else est.predict(X_test)
        )
        w2_vals.append(empirical_w2(preds, s_test))
        mse_vals.append(mean_squared_error(y_test, preds))

    ax.plot(
        w2_vals, mse_vals, marker="o", markersize=4, lw=1.8, color=color, label=label
    )
    ax.scatter(
        w2_vals[-1],
        mse_vals[-1],
        marker="*",
        s=220,
        facecolor=color,
        edgecolor="black",
        zorder=5,
    )

w2_erm = empirical_w2(y_erm, s_test)
mse_erm = mean_squared_error(y_test, y_erm)
ax.axvline(w2_erm, color="black", linestyle="--", lw=1.2, alpha=0.6)
ax.scatter(w2_erm, mse_erm, color="black", s=90, zorder=6, label="ERM")

ax.set_xlabel(r"$W_2$")
ax.set_ylabel("MSE")
ax.set_title(r"MSE vs. $W_2$")
ax.grid(True, alpha=0.3)
ax.legend()
plt.tight_layout()
plt.show()


# %%
# Scikit-learn Pipeline and GridSearchCV
# --------------------------------------
#
# Enable scikit-learn metadata routing to pass ``s`` cleanly through
# ``Pipeline`` and ``GridSearchCV``.

with sklearn.config_context(enable_metadata_routing=True):
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "model",
                FAUSTUnaware(
                    model=Ridge(),
                    penalty="w2",
                    lambda_=1.0,
                    fair_regressor=fast_rf,
                    random_state=0,
                ),
            ),
        ]
    )

    cv = GridSearchCV(
        pipe,
        param_grid={
            "model__model__alpha": [0.1, 1.0, 10.0],
            "model__lambda_": [0.5, 2.0],
        },
        scoring="neg_mean_squared_error",
        cv=3,
    )
    cv.fit(X_train, y_train, s=s_train)

    y_cv = cv.predict(X_test)
    print("Best params:", cv.best_params_)
    print(
        f"GridSearchCV FAUST-U | MSE = {mean_squared_error(y_test, y_cv):.4f}, "
        f"W2 gap = {empirical_w2(y_cv, s_test):.4f}"
    )
