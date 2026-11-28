"""
Phase stability of the BCC solid solution from DFT, for the 252 DFT alloys and
the 1000 screening candidates.

1) Formation enthalpy relative to the elements in their ground-state
   structures:  dHf = dHmix(bcc) + sum_i c_i dE_i,
   where dHmix(bcc) is the regular-solution BCC mixing enthalpy fitted to the
   SQS energies (common.fit_bcc_energy) and dE_i = E_i(bcc) - E_i(GS) >= 0 is
   the lattice stability of element i (Ti, Zr, Hf: HCP or omega; Nb, Mo, Ta:
   BCC, dE = 0) from data/pure_elements.csv. Only energy differences between
   structures of the same element enter, so the result does not depend on
   matching the absolute energies of the alloy pseudopotentials.
2) Laves-phase competition: the enthalpy change for splitting the BCC solution
   into ZrMo2 or HfMo2 (C15) plus the remaining BCC solution, minimized over
   the Laves fraction, at 0 K and at an annealing temperature (configurational
   entropy of the BCC solutions included; the Laves phase is taken as ordered).
   Laves formation enthalpies use only the Zr, Hf and Mo reference energies,
   computed with the same files as the Laves cells.

    python layer2/phase_stability.py [--t-anneal 1473] [--tol 5]

Outputs (results/layer2/):
    stability_references.csv     lattice stabilities and Laves formation enthalpies
    stability_dft_alloys.csv     dHf for the 252 DFT alloys
    stability_screening.csv      dHf and Laves driving force for the 1000 candidates
    fig_phase_stability.png      (a) dHf vs C' for the DFT alloys; (b) screening
                                 candidates: Laves driving force vs sigma_y
"""

import argparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

from common import (load, load_screening, out_path, fit_bcc_energy, bcc_mixing_enthalpy,
                    pair_mixing_enthalpy, config_entropy, ELEMENTS, PAIR_NAMES, INK_2, BLUE, ORANGE, SEQ_BLUE)

ap = argparse.ArgumentParser()
ap.add_argument("--t-anneal", type=float, default=1473.0, help="annealing temperature for the Laves check (K)")
ap.add_argument("--pure", default="data/pure_elements.csv", help="reference energies (dft_references.py)")
ap.add_argument("--tol", type=float, default=5.0, help="driving force (meV/atom) below -tol counts as a Laves risk;"
                " default matches the ~5 meV/atom error of the energy fit")
args = ap.parse_args()
T, TOL = args.t_anneal, args.tol

PURE_PATH = args.pure
PARETO_PATH = "data/pareto_updated.xlsx"
TABLE7 = ["Zr15.625Nb28.125Mo56.25", "Nb15.625Mo62.5Hf21.875", "Ti12.5Zr15.625Mo59.375Ta12.5",
          "Nb9.375Mo56.25Ta12.5Hf21.875", "Zr21.875Mo46.875Ta31.25", "Zr25Mo46.875Ta28.125",
          "Zr21.875Nb25Mo50Hf3.125", "Ti9.375Nb3.125Mo65.625Hf21.875", "Ti15.625Zr15.625Mo56.25Ta12.5",
          "Ti6.25Zr12.5Mo50Ta28.125Hf3.125"]

# ──────────────────────────────────────────────
# 1) Reference energies
# ──────────────────────────────────────────────
ref = pd.read_csv(PURE_PATH)
E = ref.set_index(["element", "structure"])["E_eV_per_atom"]
BCC_GROUND_STATE = {"Nb", "Mo", "Ta"}                 # lattice stability zero by definition
lattice = {}
for el in ELEMENTS:
    s = E.loc[el] if el in E.index.get_level_values(0) else pd.Series(dtype=float)
    if el in BCC_GROUND_STATE:
        lattice[el] = (0.0, "bcc")
        continue
    if "bcc" not in s or len(s) < 2:
        raise SystemExit(f"{PURE_PATH}: need BCC and at least one other structure for {el}")
    lattice[el] = (s["bcc"] - s.min(), s.idxmin())    # eV/atom, ground-state structure
dE = np.array([lattice[el][0] for el in ELEMENTS])

laves = {}
for A in ["Zr", "Hf"]:
    key = (f"{A}Mo2", "C15")
    if key in E.index and ("Mo", "bcc") in E.index:
        ga = E.loc[A].min()
        laves[A] = E[key] - (ga + 2 * E[("Mo", "bcc")]) / 3   # eV/atom, vs ground-state A and BCC Mo

df = load()
coef, _, _ = fit_bcc_energy(df)
W_AMo = {"Zr": coef[6 + PAIR_NAMES.index("Zr-Mo")], "Hf": coef[6 + PAIR_NAMES.index("Mo-Hf")]}

rows = [{"quantity": f"lattice stability {el} (E_bcc - E_{lattice[el][1]})", "meV_per_atom": 1000 * lattice[el][0]} for el in ELEMENTS]
for A, h in laves.items():
    x = 1 / 3
    bcc_same = W_AMo[A] * x * (1 - x) + x * lattice[A][0]            # BCC solution at A1/3 Mo2/3 vs ground state
    rows += [{"quantity": f"{A}Mo2 (C15) formation enthalpy vs ground-state elements", "meV_per_atom": 1000 * h},
             {"quantity": f"BCC {A}1/3Mo2/3 formation enthalpy vs ground-state elements", "meV_per_atom": 1000 * bcc_same}]
pd.DataFrame(rows).to_csv(out_path("stability_references.csv"), index=False)
print("=== Reference energies ===")
print(pd.DataFrame(rows).round(1).to_string(index=False))


# ──────────────────────────────────────────────
# 2) Formation enthalpy and Laves competition
# ──────────────────────────────────────────────
def dHf_bcc(C):
    """Formation enthalpy (eV/atom) of the BCC solution vs ground-state elements (regular solution)."""
    return pair_mixing_enthalpy(C, coef) + C @ dE


def laves_driving_force(C, temperature, n_grid=41):
    """Most negative free-energy change (eV/atom) for BCC -> Laves(AMo2) + BCC', over A in {Zr, Hf}."""
    G0 = dHf_bcc(C) - temperature * config_entropy(C)
    best = np.zeros(len(C))
    iMo = ELEMENTS.index("Mo")
    for A, hL in laves.items():
        iA = ELEMENTS.index(A)
        fmax = np.minimum(C[:, iA], C[:, iMo] / 2)                    # moles of AMo2 formula units per atom
        for s in np.linspace(0, 1, n_grid)[1:]:
            f = s * fmax
            frac_L = 3 * f                                            # fraction of atoms in the Laves phase
            ok = frac_L < 0.999
            Cr = C.copy()
            Cr[:, iA] -= f; Cr[:, iMo] -= 2 * f
            Cr = np.clip(Cr, 0, None)
            Cr[ok] /= (1 - frac_L[ok])[:, None]
            Gr = np.where(ok, dHf_bcc(Cr) - temperature * config_entropy(Cr), 0.0)
            G = frac_L * hL + (1 - frac_L) * Gr
            best = np.minimum(best, np.where(fmax > 0, G - G0, 0.0))
    return best


df["dHmix_bcc_meV"] = 1000 * bcc_mixing_enthalpy(df, coef)
df["dHf_GS_meV"] = df["dHmix_bcc_meV"] + 1000 * df[ELEMENTS].to_numpy() @ dE
Cd = df[ELEMENTS].to_numpy()
df["laves_dG_0K_meV"] = 1000 * laves_driving_force(Cd, 0.0)
df[f"laves_dG_{T:.0f}K_meV"] = 1000 * laves_driving_force(Cd, T)
df[["alloy", "formula"] + ELEMENTS + ["dHmix_bcc_meV", "dHf_GS_meV", "laves_dG_0K_meV", f"laves_dG_{T:.0f}K_meV",
                                      "Cprime_GPa", "C44_GPa"]].to_csv(
    out_path("stability_dft_alloys.csv"), index=False)
print("\n=== DFT alloys ===")
print(f"dHf vs ground state: {df.dHf_GS_meV.min():.0f} to {df.dHf_GS_meV.max():.0f} meV/atom; "
      f"positive in {(df.dHf_GS_meV > 0).sum()}/252")
for col in ["Cprime_GPa", "C44_GPa"]:
    print(f"  Pearson r(dHf_GS, {col}) = {stats.pearsonr(df.dHf_GS_meV, df[col])[0]:+.2f}; "
          f"r(dHmix_bcc, {col}) = {stats.pearsonr(df.dHmix_bcc_meV, df[col])[0]:+.2f}")
gIV = df[["Ti", "Zr", "Hf"]].sum(axis=1)
print(f"  Pearson r(dHf_GS, Ti+Zr+Hf fraction) = {stats.pearsonr(df.dHf_GS_meV, gIV)[0]:+.2f}")

ht = load_screening()
C = ht[ELEMENTS].to_numpy()
ht["dHf_GS_meV"] = 1000 * dHf_bcc(C)
ht["laves_dG_0K_meV"] = 1000 * laves_driving_force(C, 0.0)
ht[f"laves_dG_{T:.0f}K_meV"] = 1000 * laves_driving_force(C, T)
par = pd.read_excel(PARETO_PATH).set_index("Alloy")
ht = ht.join(par[["sigma_y_MPa", "pareto_3obj", "E_GPa", "Pugh"]], on="Alloy")
ht["table7"] = ht["Alloy"].isin(TABLE7)
ht["laves_risk"] = ht[f"laves_dG_{T:.0f}K_meV"] < -TOL
ht.to_csv(out_path("stability_screening.csv"), index=False)
front = ht["pareto_3obj"].astype(bool)
print(f"\n=== Screening candidates (Laves check at 0 K and {T:.0f} K) ===")
for name, m in [("all 1000", np.ones(len(ht), bool)), ("Pareto front", front.to_numpy()), ("Table 7", ht.table7.to_numpy())]:
    sub = ht[m]
    print(f"  {name:12s} n={len(sub):4d}  dHf>0: {(sub.dHf_GS_meV > 0).sum():4d}  "
          f"Laves favoured (< -{TOL:g} meV/atom) at 0 K: {(sub.laves_dG_0K_meV < -TOL).sum():4d}  at {T:.0f} K: {sub.laves_risk.sum():4d}")
print("\nTable 7 candidates:")
print(ht.loc[ht.table7, ["Alloy", "sigma_y_MPa", "dHf_GS_meV", "laves_dG_0K_meV", f"laves_dG_{T:.0f}K_meV"]]
      .set_index("Alloy").loc[TABLE7].round(1).to_string())
safe = ht[front & ~ht.laves_risk].sort_values("sigma_y_MPa", ascending=False)
print(f"\nPareto-front candidates without Laves risk at {T:.0f} K and G/B < 0.35, by strength:")
print(safe[safe.Pugh < 0.35][["Alloy", "sigma_y_MPa", "Pugh", "E_GPa", "dHf_GS_meV"]].head(10).round(3).to_string(index=False))

# ── figure ────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
fig.subplots_adjust(wspace=0.3)
ax = axes[0]
sc = ax.scatter(df.dHf_GS_meV, df.Cprime_GPa, c=gIV, cmap=SEQ_BLUE, s=22, edgecolors="white", linewidths=0.4)
ax.axvline(0, color=INK_2, lw=1, ls="--")
ax.set_xlabel("formation enthalpy vs ground-state elements (meV/atom)"); ax.set_ylabel("C′ (GPa)")
ax.set_title("(a) DFT alloys", loc="left", fontweight="bold")
fig.colorbar(sc, ax=ax, pad=0.02).set_label("Ti + Zr + Hf fraction")
ax = axes[1]
col = f"laves_dG_{T:.0f}K_meV"
ax.scatter(ht.loc[~front, col], ht.loc[~front, "sigma_y_MPa"], s=10, color="#c9c8c2", label="other candidates", zorder=2)
ax.scatter(ht.loc[front, col], ht.loc[front, "sigma_y_MPa"], s=22, color=BLUE, edgecolors="white", linewidths=0.4,
           label="Pareto front", zorder=3)
ax.scatter(ht.loc[ht.table7, col], ht.loc[ht.table7, "sigma_y_MPa"], s=60, facecolors="none", edgecolors=ORANGE,
           linewidths=1.6, label="Table 7", zorder=4)
ax.axvline(-TOL, color=INK_2, lw=1, ls="--")
ax.text(-TOL - 1, ax.get_ylim()[0] + 60, f"−{TOL:g} meV/atom", ha="right", va="bottom", fontsize=8.5, color=INK_2)
ax.set_xlabel(f"Laves (ZrMo₂/HfMo₂) driving force at {T:.0f} K (meV/atom)"); ax.set_ylabel("σy (MPa)")
ax.set_title("(b) screening candidates", loc="left", fontweight="bold")
ax.legend(loc="lower left", fontsize=8.5)
fig.savefig(out_path("fig_phase_stability.png")); plt.close(fig)
print(f"\nwritten to {out_path('')}")
