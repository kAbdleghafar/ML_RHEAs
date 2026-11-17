"""
Every Mo -> Zr substitution pair in the DFT dataset: two alloys with identical
Ti, Nb, Ta and Hf fractions in which part or all of the Mo is replaced by Zr.
For each pair the change (Zr-richer minus Mo-richer alloy) in the elastic
responses, the 1NN and 2NN electronic descriptors and the bcc mixing enthalpy
is tabulated, so the response is read from the full population rather than
from one example.

Outputs (results/layer2/):
    mo_zr_pairs.csv          one row per pair
    fig_mo_zr_pairs.png      (a) dB, dC', dC44 vs VEC; (b) dC44 vs d sigma(ELF_2NN)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

from common import (load, out_path, fit_bcc_energy, bcc_mixing_enthalpy,
                    INK_2, BLUE, ORANGE, AQUA, SEQ_BLUE)

df = load()
coef, _, _ = fit_bcc_energy(df)
df["dH_bcc_meV"] = 1000 * bcc_mixing_enthalpy(df, coef)

FIXED = ["Ti", "Nb", "Ta", "Hf"]
DELTA = {"VEC": "VEC", "C11_GPa": "C11", "C12_GPa": "C12", "C44_GPa": "C44", "B_GPa": "B", "Cprime_GPa": "C'",
         "A_Zener": "A_Z", "ELF_bond": "ELF_bond", "rho_bond": "rho_bond", "ELF_2NN_mid_mean": "ELF_2NN mean",
         "ELF_2NN_mid_std": "sigma(ELF_2NN)", "ELF_2NN_over_1NN": "R_2/1", "ELF_2NN_axis_anisotropy": "A_2NN",
         "dH_bcc_meV": "dH_bcc (meV/atom)"}

key = df[FIXED].round(6).apply(tuple, axis=1)
rows = []
for _, g in df.groupby(key):
    if len(g) < 2:
        continue
    for a in g.itertuples():
        for b in g.itertuples():
            if a.Mo > b.Mo + 1e-9 and np.isclose(a.Mo - b.Mo, b.Zr - a.Zr, atol=1e-6):
                r = {"Mo_alloy": a.formula, "Zr_alloy": b.formula, "dMo_to_Zr": a.Mo - b.Mo, "Hf": a.Hf,
                     "full_substitution": bool(np.isclose(b.Mo, 0) and np.isclose(a.Zr, 0)), "VEC_Mo_alloy": a.VEC}
                for col, name in DELTA.items():
                    r[f"d {name}"] = getattr(b, col) - getattr(a, col)
                r["C44 Mo alloy"], r["C44 Zr alloy"] = a.C44_GPa, b.C44_GPa
                rows.append(r)
pairs = pd.DataFrame(rows).sort_values(["Hf", "VEC_Mo_alloy"]).reset_index(drop=True)
pairs.to_csv(out_path("mo_zr_pairs.csv"), index=False)

print(f"=== {len(pairs)} Mo -> Zr substitution pairs ({int(pairs.full_substitution.sum())} full substitutions) ===")
for name in ["C11", "C12", "C44", "B", "C'", "A_Z", "ELF_bond", "sigma(ELF_2NN)", "ELF_2NN mean", "R_2/1", "A_2NN", "dH_bcc (meV/atom)"]:
    v = pairs[f"d {name}"]
    print(f"  d {name:<18} decreases in {(v < 0).sum():>2}, increases in {(v > 0).sum():>2}; median {v.median():+.3f}")
up = pairs["d C44"] > 0
print(f"\npairs where C44 rises: {up.sum()} (Hf fraction of Mo alloy: {sorted(pairs.loc[up, 'Hf'].round(3).tolist())})")
print(f"median VEC of Mo alloy: C44 rises {pairs.loc[up, 'VEC_Mo_alloy'].median():.2f}, falls {pairs.loc[~up, 'VEC_Mo_alloy'].median():.2f}")
for x in ["d sigma(ELF_2NN)", "d ELF_bond", "d A_2NN", "d R_2/1", "Hf", "VEC_Mo_alloy", "d dH_bcc (meV/atom)"]:
    rho, p = stats.spearmanr(pairs[x], pairs["d C44"])
    print(f"  Spearman(d C44, {x}) = {rho:+.2f} (p = {p:.2g})")

# ── figure ────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [1.6, 1]})
fig.subplots_adjust(wspace=0.25)
ax = axes[0]
for col, color, label in [("d B", BLUE, "ΔB"), ("d C'", ORANGE, "ΔC′"), ("d C44", AQUA, "ΔC44")]:
    ax.scatter(pairs["VEC_Mo_alloy"], pairs[col], s=34, color=color, edgecolors="white", linewidths=0.6,
               label=label, zorder=3)
ax.axhline(0, color=INK_2, lw=1)
ax.set_xlabel("VEC of the Mo-containing alloy")
ax.set_ylabel("change on Mo → Zr substitution (GPa)")
ax.legend(ncol=3, loc="lower left")
ax.set_title("(a)", loc="left", fontweight="bold")
ax = axes[1]
sc = ax.scatter(pairs["d sigma(ELF_2NN)"], pairs["d C44"], c=pairs["VEC_Mo_alloy"], cmap=SEQ_BLUE, s=40,
                edgecolors=INK_2, linewidths=0.5)
ax.axhline(0, color=INK_2, lw=1)
ax.set_xlabel("Δσ(ELF₂NN)"); ax.set_ylabel("ΔC44 (GPa)")
ax.set_title("(b)", loc="left", fontweight="bold")
fig.colorbar(sc, ax=ax, pad=0.02).set_label("VEC of Mo alloy")
fig.savefig(out_path("fig_mo_zr_pairs.png")); plt.close(fig)
print(f"\nwritten to {out_path('')}")
