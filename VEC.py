import pandas as pd
import numpy as np

# ==============================================================
#  Element order used EVERYWHERE below (no Al; Cr added):
#      Ti  Zr  Nb  Mo  Ta  Hf  V   W   Cr
#      0   1   2   3   4   5   6   7   8
#  The old version inserted a zero-filled Al column at index 6,
#  which pushed V and W to 7 and 8 while the Mo_eq block still
#  read columns 6 and 7 -> the V term picked up Al (zero) and the
#  W term picked up V. The W contribution was therefore missing
#  from Mo_eq for every W-containing alloy. Indices are now taken
#  from the IDX dictionary so they cannot drift again.
# ==============================================================

file_path = "data/data_3.xlsx"
sheet     = "High_throughput"          # or "DFT_dataset"
out_csv   = "alloys_data.csv"

df1 = pd.read_excel(file_path, sheet_name=sheet)
df1.columns = df1.columns.astype(str).str.strip()

ELEMENTS = ["Ti", "Zr", "Nb", "Mo", "Ta", "Hf", "V", "W", "Cr"]
IDX = {e: i for i, e in enumerate(ELEMENTS)}

def col(name):
    """element column, or zeros if the sheet does not contain it"""
    if name in df1.columns:
        return pd.to_numeric(df1[name], errors="coerce").fillna(0.0).to_numpy(float)
    return np.zeros(len(df1))

Ti = col("Ti"); Zr = col("Zr"); Nb = col("Nb"); Mo = col("Mo"); Ta = col("Ta")
Hf = col("Hf"); V  = col("V");  W  = col("W");  Cr = col("Cr")

tot = Ti + Zr + Nb + Mo + Ta + Hf + V + W + Cr

f_Ti = Ti / tot
f_Zr = Zr / tot
f_Nb = Nb / tot
f_Mo = Mo / tot
f_Ta = Ta / tot
f_Hf = Hf / tot
f_V  = V  / tot
f_W  = W  / tot
f_Cr = Cr / tot

# Fractions matrix — ONE definition, reused by every descriptor
C = np.column_stack([f_Ti, f_Zr, f_Nb, f_Mo, f_Ta, f_Hf, f_V, f_W, f_Cr])

epsilon_parameter: float = 1e-15
R = 8.314462618  # J/mol/K

# --------------------------------------------------------------
# 1. entropy of mixing
# --------------------------------------------------------------
Entropy   = -np.sum(C * np.log(C + epsilon_parameter), axis=1)
S_alloys  = R * Entropy

# --------------------------------------------------------------
# 2. VEC
# --------------------------------------------------------------
VEC_values = {"Ti": 4, "Zr": 4, "Nb": 5, "Mo": 6, "Ta": 5,
              "Hf": 4, "V": 5, "W": 6, "Cr": 6}
VEC_vec    = np.array([VEC_values[e] for e in ELEMENTS], float)
VEC_alloys = C @ VEC_vec

# --------------------------------------------------------------
# 3. enthalpy of mixing:  H = sum_{i<j} 4 H_ij c_i c_j
#    (Takeuchi & Inoue, kJ/mol)
# --------------------------------------------------------------
H_pair = {
    "Ti_Zr":  0, "Ti_Nb":  2, "Ti_Mo": -4, "Ti_Ta":  1, "Ti_Hf":  0,
    "Zr_Nb":  4, "Zr_Mo": -6, "Zr_Ta":  3, "Zr_Hf":  0,
    "Nb_Mo": -6, "Nb_Ta":  0, "Nb_Hf":  4,
    "Mo_Ta": -5, "Mo_Hf": -4,
    "Ta_Hf":  3,
    # V
    "V_Ti":  -2, "V_Zr":  -4, "V_Nb": -1, "V_Mo": -5, "V_Ta": -1, "V_Hf": -2,
    # W
    "W_Ti":  -7, "W_Zr":  -9, "W_Nb": -7, "W_Mo":  0, "W_Ta": -7, "W_Hf": -9,
    "W_V":   -7,
    # Cr
    "Cr_Ti": -7, "Cr_Zr": -12, "Cr_Nb": -7, "Cr_Mo": 0, "Cr_Ta": -7,
    "Cr_Hf":  -9, "Cr_V":  -2, "Cr_W":  1,
}

n  = len(ELEMENTS)
Hm = np.zeros((n, n))
for i in range(n):
    for j in range(i + 1, n):
        a, b = ELEMENTS[i], ELEMENTS[j]
        v = H_pair.get(f"{a}_{b}", H_pair.get(f"{b}_{a}", None))
        if v is None:
            print(f"WARNING: no enthalpy for {a}-{b}, treated as 0")
            v = 0.0
        Hm[i, j] = Hm[j, i] = v

H_alloys = 2.0 * np.einsum("ni,ij,nj->n", C, Hm, C)

# --------------------------------------------------------------
# 4-5. average radius and atomic size mismatch delta (%)
# --------------------------------------------------------------
radii = {"Ti": 1.47, "Zr": 1.60, "Nb": 1.46, "Mo": 1.39, "Ta": 1.46,
         "Hf": 1.59, "V": 1.34, "W": 1.41, "Cr": 1.28}
r_vec   = np.array([radii[e] for e in ELEMENTS], float)
r_bar   = C @ r_vec
delta_r = 100.0 * np.sqrt(np.sum(C * (1.0 - (r_vec / r_bar[:, None])) ** 2, axis=1))

# --------------------------------------------------------------
# 6. average electronegativity and its mismatch
# --------------------------------------------------------------
Xi = {"Ti": 1.54, "Zr": 1.33, "Nb": 1.60, "Mo": 2.16, "Ta": 1.50,
      "Hf": 1.30, "V": 1.63, "W": 2.36, "Cr": 1.66}
Xi_vec   = np.array([Xi[e] for e in ELEMENTS], float)
Xi_bar   = C @ Xi_vec
delta_Xi = np.sqrt(np.sum(C * (Xi_vec - Xi_bar[:, None]) ** 2, axis=1))

# --------------------------------------------------------------
# 7. average melting point (K)
# --------------------------------------------------------------
melting_point = {"Ti": 1941, "Zr": 2128, "Nb": 2750, "Mo": 2896, "Ta": 3290,
                 "Hf": 2506, "V": 2183, "W": 3695, "Cr": 2180}
Tm_vec  = np.array([melting_point[e] for e in ELEMENTS], float)
avg_T_m = C @ Tm_vec

# --------------------------------------------------------------
# 8. Omega = T_m S / |H|   (S in J/mol/K, H in kJ/mol)
# --------------------------------------------------------------
Omega_alloys = np.divide(
    avg_T_m * S_alloys / 1000.0,       # J/mol -> kJ/mol, same units as H
    np.abs(H_alloys),
    out=np.full_like(H_alloys, 1e6, dtype=float),
    where=np.abs(H_alloys) > 1e-12,
)

# --------------------------------------------------------------
# 9. Mo_eq  (weight percent, Bania beta-stabiliser equivalency)
#    Mo_eq = Mo + 0.28 Nb + 0.22 Ta + 0.67 V + 0.44 W + 1.6 Cr
# --------------------------------------------------------------
M_i = {"Ti": 47.87, "Zr": 91.22, "Nb": 92.91, "Mo": 95.95, "Ta": 180.95,
       "Hf": 178.49, "V": 50.94, "W": 183.84, "Cr": 52.00}
M_vec = np.array([M_i[e] for e in ELEMENTS], float)

wt      = C * M_vec
wt_pct  = 100.0 * wt / wt.sum(axis=1)[:, None]      # wt.% of each element

f_Mo_wt = wt_pct[:, IDX["Mo"]]
f_Nb_wt = wt_pct[:, IDX["Nb"]]
f_Ta_wt = wt_pct[:, IDX["Ta"]]
f_V_wt  = wt_pct[:, IDX["V"]]
f_W_wt  = wt_pct[:, IDX["W"]]
f_Cr_wt = wt_pct[:, IDX["Cr"]]

Mo_eq = (f_Mo_wt
         + 0.28 * f_Nb_wt
         + 0.22 * f_Ta_wt
         + 0.67 * f_V_wt
         + 0.44 * f_W_wt
         + 1.60 * f_Cr_wt)

# --------------------------------------------------------------
# Output
# --------------------------------------------------------------
df = pd.DataFrame({
    "S":        S_alloys,
    "VEC":      VEC_alloys,
    "H":        H_alloys,
    "Omega":    Omega_alloys,
    "delta_r":  delta_r,
    "r_bar":    r_bar,
    "avg_T_m":  avg_T_m,
    "delta_Xi": delta_Xi,
    "Xi_bar":   Xi_bar,
    "Mo_eq":    Mo_eq,
})
if "Alloy" in df1.columns:
    df.insert(0, "Alloy", df1["Alloy"].to_numpy())

df.to_csv(out_csv, index=False)
pd.set_option("display.width", 200)
print(df.round(3).to_string(index=False))
print(f"\nwritten: {out_csv}")