"""
T3 learning curve. The 51-alloy test set of the manuscript (random 80:20 split, seed 42) is
held fixed; models are retrained on nested random subsets of the 201 training alloys
(N = 40, 60, 80, 120, 160, 201), with REPS different nested orderings per size.

Models: A (unconstrained per-constant MLP), D (constrained multi-output MLP) and the
constrained gradient-boosted ensemble with hyperparameters tuned once on all 201 training
alloys and then held fixed (layer1/ensemble.py). At N = 201 every ordering is the same set,
so the spread there reflects network seed only (the ensemble is deterministic).

    python layer1/learning_curve.py   -> results/layer1/learning_curve.csv, .png
"""

import os
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(__file__))
from mlp_variants import Variant, load, metrics  # noqa: E402
from ensemble import Ensemble, PARAMS, load_params, tune  # noqa: E402

SIZES = [40, 60, 80, 120, 160, 201]
REPS = 5
OUT = "results/layer1"


def job(model, n, rep, tr, te, X, Y, params):
    sub = np.random.default_rng(rep).permutation(tr)[:n]
    m = Variant(model, seed=rep) if model in "AD" else Ensemble(params)
    m.fit(X[sub], Y[sub])
    return {"model": model, "N": n, "rep": rep, **metrics(Y[te], m.predict(X[te]))}


def main():
    _, X, Y = load()
    tr, te = train_test_split(np.arange(len(X)), test_size=0.2, random_state=42)
    params = load_params() if os.path.exists(PARAMS) else tune(X[tr], Y[tr])
    print("ensemble CV R2 (tuning):", params["xgb_cv_r2"], params["lgbm_cv_r2"])
    jobs = [(m, n, r) for m in ("A", "D", "ENS") for n in SIZES for r in range(REPS)]
    rows = Parallel(n_jobs=os.cpu_count())(delayed(job)(m, n, r, tr, te, X, Y, params) for m, n, r in jobs)
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT}/learning_curve.csv", index=False)
    cols = [f"{k}_{c}" for k in ("R2", "MAE") for c in ("C11", "C12", "C44")]
    pd.set_option("display.width", 200)
    print(df.groupby(["model", "N"])[cols].agg(["mean", "std"]).round(3).to_string())
    plot(df)


def plot(df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"A": "#257de0", "D": "#f47230", "ENS": "#00b894"}
    names = {"A": "Unconstrained MLP (A)", "D": "Constrained MLP (D)", "ENS": "Constrained ensemble"}
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharex=True)
    for ax, c in zip(axes, ("C11", "C12", "C44")):
        for m in ("A", "D", "ENS"):
            g = df[df.model == m].groupby("N")[f"MAE_{c}"]
            mu, sd = g.mean(), g.std()
            ax.errorbar(mu.index, mu.values, yerr=sd.values, color=colors[m], lw=2, marker="o", ms=6,
                        capsize=3, label=names[m])
        ax.set_title(f"$C_{{{c[1:]}}}$", loc="left")
        ax.set_xlabel("Training alloys, N")
        ax.grid(axis="y", color="#e4e4e4", lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("Test MAE (GPa), 51 fixed alloys")
    axes[0].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{OUT}/learning_curve.png", dpi=200)


if __name__ == "__main__":
    main()
