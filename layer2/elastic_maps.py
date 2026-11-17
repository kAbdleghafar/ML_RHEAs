"""
Composition-property maps taken directly from the 252 DFT calculations (no
surrogate model): bulk modulus B, tetragonal shear C', C44, Zener ratio, Pugh
ratio and Cauchy pressure against VEC; the electronic and energetic quantities
that track B, C' and C44; and relaxation-induced lattice distortion.

Outputs (results/layer2/):
    fig_elastic_maps.png        B, C', C44, A_Z, G/B, Cauchy pressure vs VEC
    fig_electronic_links.png    B vs bond charge density, C' vs bcc mixing
                                enthalpy, C44 vs 1NN bond ELF
    fig_lattice_distortion.png  relaxed 1NN bond-length spread vs nominal delta_r
    dft_correlations.csv        raw, VEC-controlled and composition-controlled
                                correlations with B, C', C44
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

from common import (load, out_path, fit_bcc_energy, bcc_mixing_enthalpy,
                    regular_solution_features, ELEMENTS, INK, INK_2, SEQ_BLUE)

df = load()
coef, _, _ = fit_bcc_energy(df)
df["dH_bcc_meV"] = 1000 * bcc_mixing_enthalpy(df, coef)
df["Pugh"] = df["G_VRH_GPa"] / df["B_VRH_GPa"]
df["group_IV"] = df[["Ti", "Zr", "Hf"]].sum(axis=1)
mo = df["Mo"].to_numpy()

# ──────────────────────────────────────────────
# 1) Elastic maps vs VEC
# ──────────────────────────────────────────────
panels = [("B_GPa", "B (GPa)", None), ("Cprime_GPa", "C′ = (C11 − C12)/2 (GPa)", None),
          ("C44_GPa", "C44 (GPa)", None), ("A_Zener", "Zener ratio A = C44/C′", 1.0),
          ("Pugh", "Pugh ratio G/B (VRH)", None), ("Cauchy_GPa", "Cauchy pressure C12 − C44 (GPa)", 0.0)]
fig, axes = plt.subplots(2, 3, figsize=(14, 8))
fig.subplots_adjust(wspace=0.4, hspace=0.35)
for ax, (col, label, ref), tag in zip(axes.flat, panels, "abcdef"):
    sc = ax.scatter(df["VEC"], df[col], c=mo, cmap=SEQ_BLUE, vmin=0, vmax=mo.max(), s=22,
                    edgecolors="white", linewidths=0.4)
    if ref is not None:
        ax.axhline(ref, color=INK_2, lw=1, ls="--")
    ax.set_xlabel("VEC"); ax.set_ylabel(label)
    ax.set_title(f"({tag})", loc="left", fontweight="bold")
cb = fig.colorbar(sc, ax=axes, shrink=0.6, pad=0.015)
cb.set_label("Mo fraction")
fig.savefig(out_path("fig_elastic_maps.png")); plt.close(fig)

# where C' is softest and where the lattice is elastically isotropic
soft = df["Cprime_GPa"] <= df["Cprime_GPa"].quantile(0.1)
bins = np.arange(4.0, df["VEC"].max() + 0.25, 0.25)
binned = df.groupby(pd.cut(df["VEC"], bins), observed=True)["A_Zener"].median()
print("=== DFT elastic maps ===")
print(f"C' softest decile (C' <= {df.loc[soft, 'Cprime_GPa'].max():.1f} GPa): VEC {df.loc[soft, 'VEC'].min():.2f}-"
      f"{df.loc[soft, 'VEC'].max():.2f}, group-IV fraction {df.loc[soft, 'group_IV'].min():.2f}-{df.loc[soft, 'group_IV'].max():.2f}")
print("median Zener ratio by VEC bin:", {str(k): round(v, 2) for k, v in binned.items()})
for lo, hi in [(4.0, 4.8), (4.8, 6.0)]:
    m = (df["VEC"] >= lo) & (df["VEC"] < hi)
    print(f"VEC {lo}-{hi} ({m.sum()} alloys): Spearman(VEC, C44) = {stats.spearmanr(df.loc[m, 'VEC'], df.loc[m, 'C44_GPa'])[0]:+.2f}, "
          f"(VEC, C') = {stats.spearmanr(df.loc[m, 'VEC'], df.loc[m, 'Cprime_GPa'])[0]:+.2f}")
print(f"A_Z > 1 in {(df['A_Zener'] > 1).sum()} alloys; Cauchy pressure > 0 in {(df['Cauchy_GPa'] > 0).sum()}/252; "
      f"G/B range {df['Pugh'].min():.2f}-{df['Pugh'].max():.2f}")

# ──────────────────────────────────────────────
# 2) Which DFT quantity tracks which response
# ──────────────────────────────────────────────
QUANT = {"rho_bond": "1NN bond-midpoint charge density", "rho_2NN_mid_mean": "2NN midpoint charge density",
         "ELF_bond": "1NN bond ELF", "ELF_mean": "cell-averaged ELF", "ELF_2NN_mid_mean": "mean 2NN ELF",
         "ELF_2NN_mid_std": "2NN ELF heterogeneity", "ELF_2NN_axis_anisotropy": "2NN ELF anisotropy",
         "V_per_atom_A3": "atomic volume", "sigma_d1": "1NN bond-length spread (relaxed)",
         "dH_bcc_meV": "bcc mixing enthalpy", "VEC": "VEC"}
RESP = {"B_GPa": "B", "Cprime_GPa": "C'", "C44_GPa": "C44"}
F = regular_solution_features(df[ELEMENTS].to_numpy())
resid_comp = lambda v: v - F @ np.linalg.lstsq(F, v, rcond=None)[0]
V = np.column_stack([np.ones(len(df)), df["VEC"]])
resid_vec = lambda v: v - V @ np.linalg.lstsq(V, v, rcond=None)[0]
rows = []
for q, qname in QUANT.items():
    x = df[q].to_numpy(float)
    for r, rname in RESP.items():
        y = df[r].to_numpy(float)
        rows.append({"quantity": qname, "column": q, "response": rname,
                     "pearson": stats.pearsonr(x, y)[0], "spearman": stats.spearmanr(x, y)[0],
                     "partial_VEC": stats.pearsonr(resid_vec(x), resid_vec(y))[0] if q != "VEC" else np.nan,
                     "partial_composition": stats.pearsonr(resid_comp(x), resid_comp(y))[0] if q != "VEC" else np.nan})
corr = pd.DataFrame(rows)
corr.to_csv(out_path("dft_correlations.csv"), index=False)
print("\n=== DFT quantity vs response (Pearson | controlled for VEC | controlled for full composition) ===")
wide = corr.pivot(index="quantity", columns="response", values=["pearson", "partial_VEC", "partial_composition"])
print(wide.reindex(columns=["B", "C'", "C44"], level=1).round(2).to_string())

fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
fig.subplots_adjust(wspace=0.35)
spec = [("rho_bond", "B_GPa", "1NN midpoint charge density (e bohr⁻³)", "B (GPa)"),
        ("dH_bcc_meV", "Cprime_GPa", "bcc mixing enthalpy (meV/atom)", "C′ (GPa)"),
        ("ELF_bond", "C44_GPa", "1NN bond-midpoint ELF", "C44 (GPa)")]
for ax, (x, y, xl, yl), tag in zip(axes, spec, "abc"):
    sc = ax.scatter(df[x], df[y], c=df["group_IV"], cmap=SEQ_BLUE, s=22, edgecolors="white", linewidths=0.4)
    r = stats.pearsonr(df[x], df[y])[0]
    ax.text(0.03, 0.95, f"r = {r:+.2f}", transform=ax.transAxes, va="top", color=INK)
    ax.set_xlabel(xl); ax.set_ylabel(yl); ax.set_title(f"({tag})", loc="left", fontweight="bold")
cb = fig.colorbar(sc, ax=axes, shrink=0.85, pad=0.015)
cb.set_label("Ti + Zr + Hf fraction")
fig.savefig(out_path("fig_electronic_links.png")); plt.close(fig)

# ──────────────────────────────────────────────
# 3) Nominal size mismatch vs actual relaxation
# ──────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(5.4, 4.2))
sc = ax.scatter(df["delta_r"], df["sigma_d1"], c=df[["Zr", "Hf"]].sum(axis=1), cmap=SEQ_BLUE,
                s=22, edgecolors="white", linewidths=0.4)
ax.set_xlabel("nominal atomic-size mismatch δr (%)")
ax.set_ylabel("relaxed 1NN bond-length spread σ(d₁) (Å)")
cb = fig.colorbar(sc, ax=ax, pad=0.02); cb.set_label("Zr + Hf fraction")
fig.savefig(out_path("fig_lattice_distortion.png")); plt.close(fig)
print(f"\nsigma(d1) vs delta_r: Pearson {stats.pearsonr(df['delta_r'], df['sigma_d1'])[0]:+.2f}, "
      f"Spearman {stats.spearmanr(df['delta_r'], df['sigma_d1'])[0]:+.2f}")
print(f"\nwritten to {out_path('')}")
