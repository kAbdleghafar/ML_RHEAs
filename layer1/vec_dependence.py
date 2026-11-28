"""
T5 dependence of C44 on VEC in the trained models, against the DFT data.

Models are trained on the 201 training alloys of the manuscript split (random, seed 42):
A (unconstrained per-constant MLP), D (constrained multi-output MLP) and the constrained
gradient-boosted ensemble (fixed hyperparameters, layer1/ensemble.py).

For each model:
- partial dependence (PD) and ICE curves: VEC is set to each grid value for every training
  alloy with the other six descriptors held fixed. Because VEC is strongly collinear with
  Mo_eq, the mean electronegativity and the melting temperature (VIF 192), most of these
  points are off the data manifold.
- accumulated local effects (ALE, 10 quantile bins of VEC): only local changes within each
  bin, at observed descriptor combinations, so no extrapolation.
Reported: the total change of each curve across the VEC range and its change below and
above VEC = 4.8, next to the DFT data.

    python layer1/vec_dependence.py   -> results/layer1/vec_dependence.csv, .png
"""

import os
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(__file__))
from mlp_variants import FEATURES, Variant, load  # noqa: E402
from ensemble import Ensemble, load_params  # noqa: E402

OUT = "results/layer1"
IV = FEATURES.index("VEC")
SPLIT = 4.8


def pd_ice(model, Xtr, grid):
    ice = np.empty((len(Xtr), len(grid)))
    for k, v in enumerate(grid):
        Xg = Xtr.copy()
        Xg[:, IV] = v
        ice[:, k] = model.predict(Xg)[:, 2]
    return ice.mean(0), ice


def ale(model, Xtr, n_bins=10):
    x = Xtr[:, IV]
    edges = np.unique(np.quantile(x, np.linspace(0, 1, n_bins + 1)))
    eff, cnt = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (x >= lo) & ((x <= hi) if hi == edges[-1] else (x < hi))
        if not m.any():
            eff.append(0.0); cnt.append(0); continue
        a, b = Xtr[m].copy(), Xtr[m].copy()
        a[:, IV], b[:, IV] = lo, hi
        eff.append(float((model.predict(b)[:, 2] - model.predict(a)[:, 2]).mean()))
        cnt.append(int(m.sum()))
    acc = np.concatenate([[0.0], np.cumsum(eff)])
    centres = (acc[:-1] + acc[1:]) / 2
    acc -= np.average(centres, weights=np.maximum(cnt, 1))
    return edges, acc


def change(xs, ys, lo, hi):
    return float(np.interp(hi, xs, ys) - np.interp(lo, xs, ys))


def main():
    d, X, Y = load()
    tr, _ = train_test_split(np.arange(len(X)), test_size=0.2, random_state=42)
    Xtr = X[tr]
    vmin, vmax = Xtr[:, IV].min(), Xtr[:, IV].max()
    grid = np.linspace(vmin, vmax, 41)
    models = {"A": Variant("A", 42).fit(Xtr, Y[tr]), "D": Variant("D", 42).fit(Xtr, Y[tr]),
              "ENS": Ensemble(load_params(), n_jobs=4).fit(Xtr, Y[tr])}
    curves, rows = {}, []
    for name, m in models.items():
        pdc, ice = pd_ice(m, Xtr, grid)
        e, a = ale(m, Xtr)
        curves[name] = (pdc, ice, e, a)
        rows.append({"model": name,
                     "PD_total": change(grid, pdc, vmin, vmax),
                     "PD_below_4.8": change(grid, pdc, vmin, SPLIT), "PD_above_4.8": change(grid, pdc, SPLIT, vmax),
                     "ALE_total": change(e, a, vmin, vmax),
                     "ALE_below_4.8": change(e, a, vmin, SPLIT), "ALE_above_4.8": change(e, a, SPLIT, vmax),
                     "ICE_frac_increasing": float((ice[:, -1] > ice[:, 0]).mean())})
    # DFT: the same changes from a binned median of the 252 alloys
    v, c = d.VEC.to_numpy(), d.C44_GPa.to_numpy()
    bins = np.unique(np.quantile(v, np.linspace(0, 1, 11)))
    mid = [(v[(v >= lo) & (v <= hi)]).mean() for lo, hi in zip(bins[:-1], bins[1:])]
    med = [np.median(c[(v >= lo) & (v <= hi)]) for lo, hi in zip(bins[:-1], bins[1:])]
    rows.append({"model": "DFT (binned median)", "PD_total": change(mid, med, vmin, vmax),
                 "PD_below_4.8": change(mid, med, vmin, SPLIT), "PD_above_4.8": change(mid, med, SPLIT, vmax)})
    out = pd.DataFrame(rows)
    out.to_csv(f"{OUT}/vec_dependence.csv", index=False)
    pd.set_option("display.width", 200)
    print(out.round(2).to_string(index=False))
    plot(d, grid, curves, (mid, med))


def plot(d, grid, curves, dft):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    blues = LinearSegmentedColormap.from_list("b", ["#cce3fd", "#6aabf1", "#257de0", "#1757ac", "#0e3d7e"])
    colors = {"A": "#257de0", "D": "#f47230", "ENS": "#00b894"}
    names = {"A": "(b) Unconstrained MLP (A)", "D": "(c) Constrained MLP (D)", "ENS": "(d) Constrained ensemble"}
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.9), sharey=True)
    ax = axes[0]
    sc = ax.scatter(d.VEC, d.C44_GPa, c=d["Mo_at%"], cmap=blues, s=18, edgecolor="white", lw=0.4)
    ax.plot(dft[0], dft[1], color="#333333", lw=2, label="binned median")
    ax.axvline(SPLIT, color="#9c9c9c", lw=1, ls=":")
    ax.set_title("(a) DFT, 252 alloys", loc="left", fontsize=11)
    ax.set_ylabel("$C_{44}$ (GPa)")
    cb = fig.colorbar(sc, ax=ax, pad=0.01)
    cb.set_label("Mo (at.%)")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    for ax, name in zip(axes[1:], ("A", "D", "ENS")):
        pdc, ice, e, a = curves[name]
        for row in ice[::5]:
            ax.plot(grid, row, color="#c8c8c8", lw=0.6)
        ax.plot(grid, pdc, color=colors[name], lw=2.2, label="partial dependence")
        ax.plot(e, a + pdc.mean(), color="#222222", lw=1.8, ls="--", label="ALE (centred on PD mean)")
        ax.axvline(SPLIT, color="#9c9c9c", lw=1, ls=":")
        ax.set_title(names[name], loc="left", fontsize=11)
    axes[1].legend(frameon=False, fontsize=8, loc="upper left")
    for ax in axes:
        ax.set_xlabel("VEC")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(f"{OUT}/vec_dependence.png", dpi=200)


if __name__ == "__main__":
    main()
