"""
How much information the DFT electronic descriptors add beyond composition,
for each elastic response (C11, C12, C44, B, C').

1) Reachability: each electronic descriptor regressed on the seven composition
   descriptors (linear and gradient boosting) and on the regular-solution
   composition features; low out-of-fold R2 means the descriptor is not a
   proxy for composition.
2) Information test: nested cross-validated RBF-SVR (hyperparameters tuned in
   the inner loop) on several descriptor sets, with paired per-fold comparison
   of composition-only vs composition + 2NN, and of the six global electronic
   descriptors vs all ten (the decoder ablation of the manuscript).
3) Permutation control: the four 2NN descriptors are permuted jointly across
   alloys and the model refitted, giving a null distribution for the 2NN gain.

    python layer2/information_test.py [--n-perm 100] [--plot-only]

Outputs (results/layer2/):
    reachability.csv, information_test_folds.csv, information_test_summary.csv,
    permutation_null.csv, fig_information_test.png (per-fold gains)
"""

import argparse
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from joblib import Parallel, delayed
from scipy import stats
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GridSearchCV, KFold, LeaveOneGroupOut, RepeatedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from common import (load, out_path, regular_solution_features, ELEMENTS, COMP7, I_G, I_DIR, I_2NN,
                    TARGETS, INK, INK_2, BLUE, ORANGE)

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--n-perm", type=int, default=100)
ap.add_argument("--plot-only", action="store_true", help="redraw the figure from saved results")
args = ap.parse_args()

SEED = 42
df = load()
groups = df["scaffold"].to_numpy()
FEATURE_SETS = {
    "composition (7)": COMP7,
    "composition + fractions": COMP7 + ELEMENTS,
    "composition + 2NN": COMP7 + I_2NN,
    "global electronic (6)": I_G + I_DIR,
    "global + 2NN (10)": I_G + I_DIR + I_2NN,
}
COMPARISONS = [("composition (7)", "composition + 2NN"), ("global electronic (6)", "global + 2NN (10)")]
GRID = {"regressor__svr__C": [3, 10, 30, 100], "regressor__svr__gamma": [0.01, 0.03, 0.1],
        "regressor__svr__epsilon": [0.03, 0.1]}


def svr():
    """RBF-SVR on standardized inputs and target, tuned by inner 5-fold CV."""
    model = TransformedTargetRegressor(make_pipeline(StandardScaler(), SVR()), transformer=StandardScaler())
    return GridSearchCV(model, GRID, cv=KFold(5, shuffle=True, random_state=0),
                        scoring="neg_mean_squared_error")


def one_fold(X, y, tr, te):
    return np.mean((svr().fit(X[tr], y[tr]).predict(X[te]) - y[te]) ** 2)


def fold_mse(X, y, splits, n_jobs=-1):
    """Out-of-fold MSE per outer fold, folds run in parallel."""
    return np.array(Parallel(n_jobs=n_jobs)(delayed(one_fold)(X, y, tr, te) for tr, te in splits))


def permuted_mse(X, y, cols, splits, seed):
    """Mean outer-fold MSE with the given columns permuted jointly across alloys."""
    Xp = X.copy()
    Xp[:, cols] = X[np.random.default_rng(seed).permutation(len(y))][:, cols]
    return fold_mse(Xp, y, splits, n_jobs=1).mean()

def plot_folds(folds):
    """Per-fold reduction of squared error from adding the 2NN descriptors, per response."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    fig.subplots_adjust(wspace=0.08)
    rng = np.random.default_rng(0)
    for ax, (base, full), color, tag in zip(axes, COMPARISONS, [BLUE, ORANGE], "ab"):
        for x, t in enumerate(TARGETS):
            a = folds[(folds.target == t) & (folds.features == base)].sort_values("fold").mse.to_numpy()
            b = folds[(folds.target == t) & (folds.features == full)].sort_values("fold").mse.to_numpy()
            red = 100 * (1 - b / a)
            ax.scatter(x + rng.uniform(-0.12, 0.12, len(red)), red, s=18, color=color, alpha=0.55,
                       edgecolors="white", linewidths=0.4, zorder=3)
            ax.hlines(red.mean(), x - 0.25, x + 0.25, color=INK, lw=2, zorder=4)
            ax.text(x + 0.28, red.mean(), f"{red.mean():+.0f}%", va="center", fontsize=8.5, color=INK)
        ax.axhline(0, color=INK_2, lw=1)
        ax.set_xticks(range(len(TARGETS))); ax.set_xticklabels(list(TARGETS))
        ax.set_title(f"({tag}) {base} → {full}", loc="left", fontweight="bold", fontsize=10)
    axes[0].set_ylabel("reduction of squared error per outer fold (%)")
    fig.savefig(out_path("fig_information_test.png")); plt.close(fig)
    print(f"\nwritten to {out_path('')}")


if args.plot_only:
    plot_folds(pd.read_csv(out_path("information_test_folds.csv")))
    raise SystemExit



# ──────────────────────────────────────────────
# 1) Reachability of the electronic descriptors from composition
# ──────────────────────────────────────────────
ELECTRONIC = ["ELF_mean", "ELF_bond", "f_cov", "rho_bond"] + I_2NN
Xc = df[COMP7].to_numpy(float)
Fr = regular_solution_features(df[ELEMENTS].to_numpy())
kf = KFold(5, shuffle=True, random_state=SEED)
r2 = lambda y, p: 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)
rows = []
for c in ELECTRONIC:
    y = df[c].to_numpy(float)
    rows.append({"descriptor": c,
                 "composition (7), linear": r2(y, cross_val_predict(LinearRegression(), Xc, y, cv=kf)),
                 "composition (7), boosting": r2(y, cross_val_predict(GradientBoostingRegressor(random_state=SEED), Xc, y, cv=kf)),
                 "regular-solution, 5-fold": r2(y, cross_val_predict(LinearRegression(fit_intercept=False), Fr, y, cv=kf)),
                 "regular-solution, LOSO": r2(y, cross_val_predict(LinearRegression(fit_intercept=False), Fr, y,
                                                                   cv=LeaveOneGroupOut(), groups=groups))})
reach = pd.DataFrame(rows)
reach.to_csv(out_path("reachability.csv"), index=False)
print("=== Out-of-fold R2 of each electronic descriptor predicted from composition ===")
print(reach.round(3).to_string(index=False))

# ──────────────────────────────────────────────
# 2) Nested-CV information test
# ──────────────────────────────────────────────
outer = list(RepeatedKFold(n_splits=5, n_repeats=3, random_state=SEED).split(df))
fold_rows, summary = [], []
for tname, col in TARGETS.items():
    y = df[col].to_numpy(float)
    mse = {}
    for sname, cols in FEATURE_SETS.items():
        mse[sname] = fold_mse(df[cols].to_numpy(float), y, outer)
        fold_rows += [{"target": tname, "features": sname, "fold": k, "mse": m} for k, m in enumerate(mse[sname])]
        summary.append({"target": tname, "features": sname, "RMSE_GPa": np.sqrt(mse[sname].mean()),
                        "R2": 1 - mse[sname].mean() / y.var()})
    for a, b in COMPARISONS:
        red = 1 - mse[b] / mse[a]
        summary.append({"target": tname, "features": f"{a} -> {b}", "mean_error_reduction": red.mean(),
                        "folds_improved": int((red > 0).sum()), "n_folds": len(red),
                        "wilcoxon_p": stats.wilcoxon(mse[a], mse[b]).pvalue})
    print(f"  done {tname}")
pd.DataFrame(fold_rows).to_csv(out_path("information_test_folds.csv"), index=False)
summ = pd.DataFrame(summary)
summ.to_csv(out_path("information_test_summary.csv"), index=False)
print("\n=== Nested-CV RMSE (GPa) by descriptor set ===")
print(summ.dropna(subset=["RMSE_GPa"]).pivot(index="target", columns="features", values="RMSE_GPa")
      .loc[list(TARGETS), list(FEATURE_SETS)].round(3).to_string())
print("\n=== Paired comparisons (fractional reduction of squared error per fold) ===")
print(summ.dropna(subset=["mean_error_reduction"])[["target", "features", "mean_error_reduction", "folds_improved",
                                                     "n_folds", "wilcoxon_p"]].round(4).to_string(index=False))

# ──────────────────────────────────────────────
# 3) Permutation control for the 2NN descriptors
# ──────────────────────────────────────────────
light = list(KFold(5, shuffle=True, random_state=SEED).split(df))
perm_rows = []
for tname, col in TARGETS.items():
    y = df[col].to_numpy(float)
    for base, full in COMPARISONS:
        Xb, Xf = df[FEATURE_SETS[base]].to_numpy(float), df[FEATURE_SETS[full]].to_numpy(float)
        k2 = [FEATURE_SETS[full].index(c) for c in I_2NN]
        base_mse, true_mse = fold_mse(Xb, y, light).mean(), fold_mse(Xf, y, light).mean()
        null = np.array(Parallel(n_jobs=-1)(delayed(permuted_mse)(Xf, y, k2, light, SEED + i)
                                            for i in range(args.n_perm)))
        perm_rows.append({"target": tname, "comparison": f"{base} -> {full}",
                          "gain_true": 1 - true_mse / base_mse,
                          "gain_null_median": 1 - np.median(null) / base_mse,
                          "gain_null_95": 1 - np.quantile(null, 0.05) / base_mse,
                          "p_value": (1 + np.sum(null <= true_mse)) / (1 + args.n_perm)})
        print(f"  permutation {tname}: {base} -> {full} done")
perm = pd.DataFrame(perm_rows)
perm.to_csv(out_path("permutation_null.csv"), index=False)
print(f"\n=== Permutation control ({args.n_perm} joint permutations of the 2NN descriptors) ===")
print(perm.round(4).to_string(index=False))

plot_folds(pd.DataFrame(fold_rows))
