import numpy as np, pandas as pd

ELS = ["Ti", "Zr", "Nb", "Mo", "Ta", "Hf"]
ALPHA = 1.0 / 12.0
T, KB = 300.0, 8.617333e-5          # eV/K
EDOT0, EDOT = 1e4, 1e-3
LNR = np.log(EDOT0 / EDOT)
TAYLOR = 3.06
J_PER_EV = 1.602176634e-19

s2 = pd.read_excel("data/data_3.xlsx", sheet_name="High_throughput")
vol = pd.read_excel("data/volume_with_deltaV.xlsx", sheet_name="screening_1000")
assert (s2["Alloy"].values == vol["Alloy"].values).all()

# (route, volume column, misfit column). The workbook holds the linear (Vegard) route;
# the MLP route and the linear-vs-MLP comparison run only if its columns are present.
ROUTES = [("linear", "V_per_atom", "sum_c_dV2_A6"),
          ("MLP", "V_per_atom_MLP_comp", "sum_c_dV2_MLP")]
ROUTES = [r for r in ROUTES if {r[1], r[2]} <= set(vol.columns)]
print("routes:", ", ".join(r[0] for r in ROUTES))

mu = 0.5 * (s2["G_MLP"].to_numpy(float) + s2["G_ENS"].to_numpy(float))      # GPa
nu = 0.5 * (s2["nu_MLP"].to_numpy(float) + s2["nu_ENS"].to_numpy(float))
E = s2["E_mean"].to_numpy(float)
pugh = s2["Pugh_mean"].to_numpy(float)


def sigma_y(V_atom, sum_cdV2):
    """Maresca-Curtin, Eqs. (3.7.3)-(3.7.5). V in A^3, sum_cdV2 in A^6 -> MPa."""
    a = (2.0 * V_atom) ** (1.0 / 3.0)            # bcc, 2 atoms per cell
    b = np.sqrt(3.0) / 2.0 * a                   # Angstrom
    f = (1.0 + nu) / (1.0 - nu)
    misfit = sum_cdV2 / b ** 6                   # dimensionless

    tau0 = 0.040 * ALPHA ** (-1 / 3) * mu * f ** (4 / 3) * misfit ** (2 / 3)     # GPa
    dEb_GPa_A3 = 2.00 * ALPHA ** (1 / 3) * mu * b ** 3 * f ** (2 / 3) * misfit ** (1 / 3)
    dEb = dEb_GPa_A3 * 1e9 * 1e-30 / J_PER_EV    # eV

    x = KB * T * LNR / dEb
    hi = tau0 * np.clip(1.0 - x, 0.0, None) ** (2 / 3)
    lo = tau0 * np.exp(-(1.0 / 0.51) * x)
    tau = np.where(hi >= 0.5 * tau0, hi, lo)
    return TAYLOR * tau * 1000.0, dEb, tau0 * 1000.0


def pareto(objs):
    """objs: columns already oriented so that LARGER is better. Returns bool mask."""
    n = len(objs)
    keep = np.ones(n, bool)
    for i in range(n):
        if not keep[i]:
            continue
        dom = np.all(objs >= objs[i], axis=1) & np.any(objs > objs[i], axis=1)
        if dom.any():
            keep[i] = False
    return keep


rows = {}
for tag, vcol, scol in ROUTES:
    sy, dEb, tau0 = sigma_y(vol[vcol].to_numpy(float), vol[scol].to_numpy(float))
    rows[tag] = sy
    print(f"--- sigma_y from {tag} misfit volumes ---")
    print(f"  range {sy.min():.0f}-{sy.max():.0f} MPa   median {np.median(sy):.0f}   "
          f"n>1000 MPa: {(sy > 1000).sum()}")
    print(f"  dE_b  {dEb.min():.3f}-{dEb.max():.3f} eV")

sy_lin, sy_mlp = rows["linear"], rows.get("MLP")   # sy_mlp is None without the MLP route

if sy_mlp is not None:
    print("\n--- agreement ---")
    print(f"  Pearson  {np.corrcoef(sy_lin, sy_mlp)[0,1]:.4f}")
    print(f"  Spearman {pd.Series(sy_lin).corr(pd.Series(sy_mlp), method='spearman'):.4f}")
    d = sy_mlp - sy_lin
    print(f"  mean signed diff {d.mean():+.0f} MPa   MAD {np.abs(d).mean():.0f} MPa   "
          f"max |diff| {np.abs(d).max():.0f} MPa")

# ---------------- Pareto fronts ----------------
res = {}
for tag, sy in rows.items():
    two = pareto(np.column_stack([E, -pugh]))
    three = pareto(np.column_stack([E, -pugh, sy]))
    shortlist = three & (sy > 1200) & (pugh < 0.35)
    res[tag] = dict(two=two, three=three, short=shortlist, sy=sy)
    print(f"\n{tag}: 2-objective front {two.sum()}   3-objective front {three.sum()}   "
          f"shortlist (sy>1200, G/B<0.35) {shortlist.sum()}")

a, b_ = res["linear"], res.get("MLP")
if b_ is not None:
    inter = (a["three"] & b_["three"]).sum()
    union = (a["three"] | b_["three"]).sum()
    print(f"\n3-objective front overlap: {inter} common, Jaccard {inter/union:.3f}")
    print(f"  only linear: {(a['three'] & ~b_['three']).sum()}   only MLP: {(~a['three'] & b_['three']).sum()}")

    si, su = (a["short"] & b_["short"]).sum(), (a["short"] | b_["short"]).sum()
    print(f"shortlist overlap: {si} common of {su} union")

names = s2["Alloy"].to_numpy()
print("\nTable 9 shortlist, linear route:")
for i in np.flatnonzero(a["short"])[np.argsort(-sy_lin[a["short"]])]:
    mlp = f"  sy_MLP={sy_mlp[i]:7.0f}" if sy_mlp is not None else ""
    print(f"  {names[i]:42s} sy_lin={sy_lin[i]:7.0f}{mlp}  G/B={pugh[i]:.3f}  E={E[i]:.0f}")

if b_ is not None:
    print("\nMLP-route shortlist members absent from the linear one:")
    extra = b_["short"] & ~a["short"]
    for nm, s, sm in zip(names[extra], sy_lin[extra], sy_mlp[extra]):
        print(f"  {nm:42s} sy_lin={s:7.0f}  sy_MLP={sm:7.0f}")

out = vol[["Alloy"] + ELS].copy()
out["E_mean_GPa"], out["Pugh_mean"] = E, pugh
for key, col in [("sy", "sigma_y_{}_MPa"), ("three", "pareto3_{}"), ("short", "shortlist_{}")]:
    for tag, r in res.items():
        out[col.format(tag)] = r[key]
out.to_excel("yield_strength_comparison.xlsx", index=False)
print("\nwritten: yield_strength_comparison.xlsx")