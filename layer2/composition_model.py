"""
Regular-solution decomposition of the DFT data: every property is written as
six pure-element terms plus one interaction term per element pair,

    P = sum_i c_i P_i + sum_{i<j} c_i c_j W_ij,

and fitted by least squares (no descriptors, no nonlinear learning). Applied
to C11, C12, C44, B and C', the W_ij show where each elastic response departs
from additivity. Applied to the SQS total energies, the W_ij are bcc pair
interactions and E - sum_i c_i E_i is the bcc mixing enthalpy of each alloy.

Optional: data/pure_elements.csv (columns element, structure, E_eV_per_atom),
computed with the same pseudopotentials, functional, cutoff and smearing as the
alloys, adds the formation enthalpy relative to the elements in their ground-
state structures (hcp Ti, Zr, Hf; bcc Nb, Mo, Ta).

Outputs (results/layer2/):
    composition_model_coefficients.csv   P_i and W_ij with standard errors and t
    composition_model_cv.csv             random 5-fold, scaffold 5-fold, LOSO
    bcc_pair_interactions.csv            W_ij (energy) vs Takeuchi-Inoue values
    bcc_stability_dft_alloys.csv         per-alloy mixing enthalpy and T*
    bcc_stability_screening.csv          the same for the 1000 candidates
    fig_binary_terms.png                 W_ij maps for B, C', C44 and energy
"""

import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from sklearn.model_selection import KFold, GroupKFold, LeaveOneGroupOut

from common import (load, load_screening, out_path, fit_bcc_energy, bcc_mixing_enthalpy,
                    pair_mixing_enthalpy, regular_solution_features, config_entropy,
                    ELEMENTS, PAIRS, PAIR_NAMES, TARGETS, EV_TO_KJMOL, INK, INK_2, DIVERGING)

PURE_PATH = "data/pure_elements.csv"
# Takeuchi & Inoue (2005) equiatomic binary mixing enthalpies, kJ/mol (as in VEC.py)
TAKEUCHI = {"Ti-Zr": 0, "Ti-Nb": 2, "Ti-Mo": -4, "Ti-Ta": 1, "Ti-Hf": 0, "Zr-Nb": 4, "Zr-Mo": -6,
            "Zr-Ta": 3, "Zr-Hf": 0, "Nb-Mo": -6, "Nb-Ta": 0, "Nb-Hf": 4, "Mo-Ta": -5, "Mo-Hf": -4, "Ta-Hf": 3}

df = load()
F = regular_solution_features(df[ELEMENTS].to_numpy())
groups = df["scaffold"].to_numpy()


def ols(F, y):
    coef, *_ = np.linalg.lstsq(F, y, rcond=None)
    res = y - F @ coef
    s2 = res @ res / (len(y) - F.shape[1])
    return coef, np.sqrt(np.diag(s2 * np.linalg.inv(F.T @ F)))


def pooled_oof(F, y, splits):
    p = np.empty_like(y)
    for tr, te in splits:
        p[te] = F[te] @ np.linalg.lstsq(F[tr], y[tr], rcond=None)[0]
    return p


SPLITS = {"random 5-fold": list(KFold(5, shuffle=True, random_state=42).split(F)),
          "scaffold 5-fold": list(GroupKFold(5).split(F, groups=groups)),
          "LOSO": list(LeaveOneGroupOut().split(F, groups=groups))}

# ──────────────────────────────────────────────
# 1) Elastic responses
# ──────────────────────────────────────────────
coef_rows, cv_rows, W = [], [], {}
for name, col in TARGETS.items():
    y = df[col].to_numpy(float)
    coef, se = ols(F, y)
    W[name] = (coef[6:], coef[6:] / se[6:])
    terms = ELEMENTS + PAIR_NAMES
    for k, term in enumerate(terms):
        coef_rows.append({"property": name, "term": term, "kind": "pure" if k < 6 else "pair",
                          "value_GPa": coef[k], "se": se[k], "t": coef[k] / se[k]})
    for split, sp in SPLITS.items():
        p = pooled_oof(F, y, sp)
        cv_rows.append({"property": name, "split": split, "R2": 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2),
                        "MAE_GPa": np.mean(np.abs(y - p)), "RMSE_GPa": np.sqrt(np.mean((y - p) ** 2))})
coefs = pd.DataFrame(coef_rows); cv = pd.DataFrame(cv_rows)
coefs.to_csv(out_path("composition_model_coefficients.csv"), index=False)
cv.to_csv(out_path("composition_model_cv.csv"), index=False)

print("=== Composition model: pooled out-of-fold R2 ===")
print(cv.pivot(index="property", columns="split", values="R2").loc[list(TARGETS)].round(3).to_string())
print("\npure-element values (GPa):")
print(coefs[coefs.kind == "pure"].pivot(index="term", columns="property", values="value_GPa")
      .loc[ELEMENTS, list(TARGETS)].round(1).to_string())
print("\nlargest binary terms per property (GPa, |t| in brackets):")
for name in TARGETS:
    s = coefs[(coefs.property == name) & (coefs.kind == "pair")].reindex(
        coefs[(coefs.property == name) & (coefs.kind == "pair")].value_GPa.abs().sort_values(ascending=False).index)
    print(f"  {name:>3}: " + ", ".join(f"{r.term} {r.value_GPa:+.0f} [{abs(r.t):.1f}]" for r in s.head(6).itertuples()))

# ──────────────────────────────────────────────
# 2) bcc energetics
# ──────────────────────────────────────────────
coefE, seE, sE = fit_bcc_energy(df)
yE = df["E_total_eV_per_atom"].to_numpy()
print("\n=== bcc energetics: regular-solution fit of SQS energies ===")
print(f"residual std {1000 * sE:.1f} meV/atom; out-of-fold RMSE " + ", ".join(
    f"{k} {1000 * np.sqrt(np.mean((yE - pooled_oof(F, yE, sp)) ** 2)):.1f}" for k, sp in SPLITS.items()) + " meV/atom")
pair_tab = pd.DataFrame({"pair": PAIR_NAMES, "W_meV_per_atom": 1000 * coefE[6:], "t": coefE[6:] / seE[6:],
                         "dH_equiatomic_kJ_per_mol": coefE[6:] / 4 * EV_TO_KJMOL,
                         "Takeuchi_Inoue_kJ_per_mol": [TAKEUCHI[p] for p in PAIR_NAMES]})
pair_tab.sort_values("dH_equiatomic_kJ_per_mol").to_csv(out_path("bcc_pair_interactions.csv"), index=False)
print(pair_tab.sort_values("dH_equiatomic_kJ_per_mol").round({"W_meV_per_atom": 0, "t": 1, "dH_equiatomic_kJ_per_mol": 1})
      .to_string(index=False))
W["ΔH_mix (bcc)"] = (1000 * coefE[6:], coefE[6:] / seE[6:])

S = config_entropy(df[ELEMENTS].to_numpy())
df["dH_bcc_meV"] = 1000 * bcc_mixing_enthalpy(df, coefE)
df["T_star_K"] = np.where(df.dH_bcc_meV > 0, df.dH_bcc_meV / 1000 / S, 0.0)
stab_cols = ["alloy", "formula"] + ELEMENTS + ["dH_bcc_meV", "T_star_K", "Cprime_GPa", "C44_GPa"]

# optional ground-state reference (pure elements computed with identical settings)
if os.path.exists(PURE_PATH):
    pure = pd.read_csv(PURE_PATH)
    gs = pure.loc[pure.groupby("element")["E_eV_per_atom"].idxmin()].set_index("element")
    bcc = pure[pure.structure.str.lower() == "bcc"].set_index("element")["E_eV_per_atom"]
    C = df[ELEMENTS].to_numpy()
    df["dHf_ground_state_meV"] = 1000 * (yE - C @ gs.loc[ELEMENTS, "E_eV_per_atom"].to_numpy())
    stab_cols.append("dHf_ground_state_meV")
    print("\nground-state structures:", gs["structure"].to_dict())
    if set(ELEMENTS) <= set(bcc.index):
        df["dH_bcc_direct_meV"] = 1000 * (yE - C @ bcc.loc[ELEMENTS].to_numpy())
        stab_cols.append("dH_bcc_direct_meV")
        print("fitted vs computed bcc reference energies (meV/atom):",
              {e: round(1000 * (coefE[k] - bcc[e]), 1) for k, e in enumerate(ELEMENTS)})
    print(f"dHf vs ground state: {df.dHf_ground_state_meV.min():.0f} to {df.dHf_ground_state_meV.max():.0f} meV/atom; "
          f"positive (bcc alloy above its elements) in {(df.dHf_ground_state_meV > 0).sum()}/252")
    print(f"Pearson r(dHf_gs, C') = {df.dHf_ground_state_meV.corr(df.Cprime_GPa):+.2f}, "
          f"r(dHf_gs, C44) = {df.dHf_ground_state_meV.corr(df.C44_GPa):+.2f}")
else:
    print(f"\n[{PURE_PATH} not found] formation enthalpy vs ground-state elements skipped; provide pure-element "
          "energies (Ti/Zr/Hf hcp and bcc, Nb/Mo/Ta bcc) computed with the alloy settings.")
df[stab_cols].to_csv(out_path("bcc_stability_dft_alloys.csv"), index=False)
print(f"\nDFT alloys: dH_mix(bcc) {df.dH_bcc_meV.min():.0f} to {df.dH_bcc_meV.max():.0f} meV/atom, "
      f"positive in {(df.dH_bcc_meV > 0).sum()}/252; max T* {df.T_star_K.max():.0f} K")

ht = load_screening()
Ch = ht[ELEMENTS].to_numpy()
ht["dH_bcc_meV"] = 1000 * pair_mixing_enthalpy(Ch, coefE)
ht["T_star_K"] = np.where(ht.dH_bcc_meV > 0, ht.dH_bcc_meV / 1000 / config_entropy(Ch), 0.0)
ht[["Alloy"] + ELEMENTS + ["dH_bcc_meV", "T_star_K"]].to_csv(out_path("bcc_stability_screening.csv"), index=False)
print(f"screening candidates: dH_mix(bcc) > 0 for {(ht.dH_bcc_meV > 0).sum()}/1000; T* > 1000 K for {(ht.T_star_K > 1000).sum()}")

# ──────────────────────────────────────────────
# 3) What drives each response's pair terms (15 pairs)
# ──────────────────────────────────────────────
# elemental values as in VEC.py
RADIUS = {"Ti": 1.47, "Zr": 1.60, "Nb": 1.46, "Mo": 1.39, "Ta": 1.46, "Hf": 1.59}
VALENCE = {"Ti": 4, "Zr": 4, "Nb": 5, "Mo": 6, "Ta": 5, "Hf": 4}
CHI = {"Ti": 1.54, "Zr": 1.33, "Nb": 1.60, "Mo": 2.16, "Ta": 1.50, "Hf": 1.30}
drivers = pd.DataFrame({
    "size mismatch (Δr)²": [(RADIUS[ELEMENTS[i]] - RADIUS[ELEMENTS[j]]) ** 2 for i, j in PAIRS],
    "valence mismatch (ΔVEC)²": [(VALENCE[ELEMENTS[i]] - VALENCE[ELEMENTS[j]]) ** 2 for i, j in PAIRS],
    "electronegativity mismatch (Δχ)²": [(CHI[ELEMENTS[i]] - CHI[ELEMENTS[j]]) ** 2 for i, j in PAIRS],
    "bcc mixing enthalpy": coefE[6:]}, index=PAIR_NAMES)
from scipy.stats import spearmanr
drv = pd.DataFrame({name: {k: spearmanr(W[name][0], drivers[k])[0] for k in drivers} for name in TARGETS}).T
mo = np.array(["Mo" in p for p in PAIR_NAMES])
drv["mean W, Mo pairs (GPa)"] = [W[n][0][mo].mean() for n in TARGETS]
drv["mean W, other pairs (GPa)"] = [W[n][0][~mo].mean() for n in TARGETS]
drv.to_csv(out_path("pair_term_drivers.csv"))
print("\n=== Spearman, across the 15 pairs, between each response's W_ij and pair properties ===")
print(drv.round(2).to_string())

# ──────────────────────────────────────────────
# 4) Figure: binary-term maps
# ──────────────────────────────────────────────
show = [("B", "B (GPa)"), ("C'", "C′ (GPa)"), ("C44", "C44 (GPa)"), ("ΔH_mix (bcc)", "energy (meV/atom)")]
fig, axes = plt.subplots(1, 4, figsize=(18, 4.0))
fig.subplots_adjust(wspace=0.45)
for ax, (key, title), tag in zip(axes, show, "abcd"):
    vals, tvals = W[key]
    M = np.full((6, 6), np.nan)
    for (i, j), v in zip(PAIRS, vals):
        M[j, i] = v
    lim = np.nanmax(np.abs(M))
    im = ax.imshow(M, cmap=DIVERGING, norm=TwoSlopeNorm(0, -lim, lim))
    for (i, j), v, t in zip(PAIRS, vals, tvals):
        dark = abs(v) > 0.6 * lim
        ax.text(i, j, f"{v:.0f}", ha="center", va="center", fontsize=8.5,
                color="white" if dark else (INK if abs(t) >= 2 else INK_2),
                fontweight="bold" if abs(t) >= 2 else "normal")
    ax.set_xticks(range(6)); ax.set_xticklabels(ELEMENTS)
    ax.set_yticks(range(6)); ax.set_yticklabels(ELEMENTS)
    ax.grid(False)
    ax.set_title(f"({tag}) {title}", loc="left", fontweight="bold")
    fig.colorbar(im, ax=ax, shrink=0.75, pad=0.03)
fig.text(0.5, 0.02, "Binary interaction terms W_ij of the regular-solution fit; bold: |t| ≥ 2", ha="center", color=INK_2)
fig.savefig(out_path("fig_binary_terms.png")); plt.close(fig)
print(f"\nwritten to {out_path('')}")
