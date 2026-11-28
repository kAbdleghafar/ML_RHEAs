"""
Solid-solution strengthening of the 252 DFT alloys (T12), with no surrogate model.

The Maresca-Curtin edge-dislocation model (Eqs. 3.6.3-3.6.5 of the manuscript, as in
sigma_y.py) is evaluated with the DFT Voigt-Reuss-Hill shear modulus and Poisson ratio of
each alloy and with misfit volumes from the Vegard fit of the DFT atomic volumes
(data/volume_with_deltaV.xlsx, sheet linear_fit). The result is related to composition,
to the elastic responses and to the BCC formation enthalpy of layer2/phase_stability.py
(run that first; its stability_dft_alloys.csv is read if present).

    python layer2/dft_strength.py   -> results/layer2/strength_dft_alloys.csv, fig_strength_dft.png
"""

import os

import numpy as np
import pandas as pd

from common import DATA_PATH, out_path

ELS = ["Ti", "Zr", "Nb", "Mo", "Ta", "Hf"]
ALPHA, T, KB = 1.0 / 12.0, 300.0, 8.617333e-5
LNR, TAYLOR, J_PER_EV = np.log(1e4 / 1e-3), 3.06, 1.602176634e-19


def sigma_y(Vbar, sum_cdV2, mu, nu):
    a = (2.0 * Vbar) ** (1 / 3)
    b = np.sqrt(3.0) / 2.0 * a
    f = (1 + nu) / (1 - nu)
    misfit = sum_cdV2 / b ** 6
    tau0 = 0.040 * ALPHA ** (-1 / 3) * mu * f ** (4 / 3) * misfit ** (2 / 3)
    dEb = 2.00 * ALPHA ** (1 / 3) * mu * b ** 3 * f ** (2 / 3) * misfit ** (1 / 3) * 1e9 * 1e-30 / J_PER_EV
    x = KB * T * LNR / dEb
    hi = tau0 * np.clip(1 - x, 0, None) ** (2 / 3)
    lo = tau0 * np.exp(-x / 0.51)
    return TAYLOR * np.where(hi >= 0.5 * tau0, hi, lo) * 1000.0, dEb


def main():
    d = pd.read_csv(DATA_PATH)
    Vi = pd.read_excel("data/volume_with_deltaV.xlsx", sheet_name="linear_fit").set_index("element")["V_i_linear_A3"]
    C = d[[f"{e}_at%" for e in ELS]].to_numpy(float)
    C /= C.sum(1, keepdims=True)
    V = Vi[ELS].to_numpy(float)
    Vbar = C @ V
    dV = V[None, :] - Vbar[:, None]
    s = (C * dV ** 2).sum(1)
    sy, dEb = sigma_y(Vbar, s, d.G_VRH_GPa.to_numpy(float), d.nu_VRH.to_numpy(float))
    out = d[["alloy", "formula", "VEC", "G_VRH_GPa", "nu_VRH", "Cprime_GPa", "C44_GPa"] + [f"{e}_at%" for e in ELS]].copy()
    out["deltaV"] = np.sqrt(s) / Vbar
    out["dEb_eV"], out["sigma_y_MPa"] = dEb, sy
    st = out_path("stability_dft_alloys.csv")
    if os.path.exists(st):
        out = out.merge(pd.read_csv(st)[["alloy", "dHmix_bcc_meV", "dHf_GS_meV", "laves_dG_1473K_meV"]], on="alloy", how="left")
    out["ZrHf_x_Mo"] = (out["Zr_at%"] + out["Hf_at%"]) * out["Mo_at%"] / 1e4
    out.to_csv(out_path("strength_dft_alloys.csv"), index=False)

    print(f"sigma_y: {sy.min():.0f}-{sy.max():.0f} MPa, median {np.median(sy):.0f}; "
          f"{(sy > 1000).sum()} of {len(sy)} above 1000 MPa")
    cols = ["deltaV", "G_VRH_GPa", "VEC", "Cprime_GPa", "C44_GPa", "ZrHf_x_Mo"] + \
        [c for c in ("dHmix_bcc_meV", "dHf_GS_meV") if c in out]
    print("Spearman rho with sigma_y:", out[cols].corrwith(out.sigma_y_MPa, method="spearman").round(2).to_dict())
    # split into misfit and modulus contributions: log sigma = a log(misfit) + b log(mu) at fixed nu
    A = np.column_stack([np.ones(len(out)), np.log(out.deltaV), np.log(out.G_VRH_GPa)])
    coef, *_ = np.linalg.lstsq(A, np.log(out.sigma_y_MPa), rcond=None)
    r = np.log(out.sigma_y_MPa) - A @ coef
    print(f"log-linear fit: exponent on deltaV {coef[1]:.2f}, on G {coef[2]:.2f}, R2 "
          f"{1 - r.var() / np.log(out.sigma_y_MPa).var():.3f}")
    var_m = np.var(coef[1] * np.log(out.deltaV)); var_g = np.var(coef[2] * np.log(out.G_VRH_GPa))
    print(f"variance of log sigma_y from misfit {var_m:.3f}, from G {var_g:.3f}")
    top = out.nlargest(10, "sigma_y_MPa")
    print(top[["formula", "sigma_y_MPa", "deltaV", "G_VRH_GPa"] + [c for c in ("dHf_GS_meV",) if c in out]].round(3).to_string(index=False))
    if "dHf_GS_meV" in out:
        q = out.sigma_y_MPa >= out.sigma_y_MPa.quantile(0.9)
        print(f"top decile of sigma_y: median dHf {out.dHf_GS_meV[q].median():.0f} meV/atom vs "
              f"{out.dHf_GS_meV[~q].median():.0f} for the rest; Zr+Hf >= 12.5 and Mo >= 25 at.% in "
              f"{((out['Zr_at%'] + out['Hf_at%'] >= 12.5) & (out['Mo_at%'] >= 25))[q].sum()} of {q.sum()}")
        risk = out.laves_dG_1473K_meV < -5
        print(f"Laves risk at 1473 K (< -5 meV/atom): {risk.sum()} of 252 DFT alloys; "
              f"{risk[q].sum()} of {q.sum()} in the top strength decile; "
              f"median sigma_y {out.sigma_y_MPa[risk].median():.0f} (risk) vs {out.sigma_y_MPa[~risk].median():.0f} MPa")
        print("Spearman rho(sigma_y, Laves dG 1473 K):",
              round(out.sigma_y_MPa.corr(out.laves_dG_1473K_meV, method="spearman"), 2))
    plot(out)


def plot(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    blues = LinearSegmentedColormap.from_list("b", ["#cce3fd", "#6aabf1", "#257de0", "#1757ac", "#0e3d7e"])
    n = 3 if "laves_dG_1473K_meV" in out else 2
    fig, axes = plt.subplots(1, n, figsize=(4.6 * n, 3.9))
    panels = [("deltaV", "Normalized volume misfit δV"), ("G_VRH_GPa", "Shear modulus G (GPa, DFT VRH)")]
    if n == 3:
        panels.append(("laves_dG_1473K_meV", "Laves driving force at 1473 K (meV/atom)"))
    for k, (ax, (col, lab)) in enumerate(zip(axes, panels)):
        sc = ax.scatter(out[col], out.sigma_y_MPa, c=out["Mo_at%"], cmap=blues, s=18, edgecolor="white", lw=0.4)
        ax.set_xlabel(lab)
        ax.set_title(f"({'abc'[k]})", loc="left")
        if col == "laves_dG_1473K_meV":
            ax.axvline(-5, color="#9c9c9c", lw=1, ls=":")
            ax.text(-7, ax.get_ylim()[1] * 0.97, "Laves risk", ha="right", va="top", fontsize=9, color="#555555")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("σ$_y$ at 300 K (MPa)")
    fig.colorbar(sc, ax=axes[-1], pad=0.01).set_label("Mo (at.%)")
    fig.tight_layout()
    fig.savefig(out_path("fig_strength_dft.png"), dpi=200)


if __name__ == "__main__":
    main()
