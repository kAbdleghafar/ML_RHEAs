"""
Shared data, descriptor sets and plotting style for the DFT-insight (layer 2)
analyses. Run every layer2 script from the repository root, e.g.

    python layer2/elastic_maps.py
"""

import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

DATA_PATH = "data/C44_extended_2NN_network_descriptors.csv"
SCREEN_PATH = "data/data_3.xlsx"          # sheet High_throughput: 1000 screening candidates
OUT_DIR = "results/layer2"

ELEMENTS = ["Ti", "Zr", "Nb", "Mo", "Ta", "Hf"]
PAIRS = [(i, j) for i in range(6) for j in range(i + 1, 6)]
PAIR_NAMES = [f"{ELEMENTS[i]}-{ELEMENTS[j]}" for i, j in PAIRS]

# seven composition-derived descriptors of the screening models
COMP7 = ["VEC", "r_bar", "Xi_bar", "avg_T_m", "delta_r", "delta_Xi", "Mo_eq"]
# electronic channels of the C44 decoder (manuscript Eqs. 2.7.1-2.7.3)
I_G = ["ELF_mean", "Xi_bar", "VEC"]
I_DIR = ["ELF_bond", "f_cov", "rho_bond"]
I_2NN = ["ELF_2NN_mid_mean", "ELF_2NN_mid_std", "ELF_2NN_over_1NN", "ELF_2NN_axis_anisotropy"]

# elastic responses: the three cubic constants plus the bulk modulus and the
# tetragonal shear modulus (C11 = B + 4C'/3, C12 = B - 2C'/3)
TARGETS = {"C11": "C11_GPa", "C12": "C12_GPa", "C44": "C44_GPa", "B": "B_GPa", "C'": "Cprime_GPa"}

KB_EV = 8.617333e-5                       # eV/K
EV_TO_KJMOL = 96.485


def load():
    """252-alloy DFT table with element fractions, B, C', Cauchy pressure and scaffold."""
    df = pd.read_csv(DATA_PATH)
    df.columns = df.columns.str.strip()
    C = fractions(df, [f"{e}_at%" for e in ELEMENTS])
    for k, e in enumerate(ELEMENTS):
        df[e] = C[:, k]
    df["B_GPa"] = (df["C11_GPa"] + 2 * df["C12_GPa"]) / 3
    df["Cprime_GPa"] = (df["C11_GPa"] - df["C12_GPa"]) / 2
    df["Cauchy_GPa"] = df["C12_GPa"] - df["C44_GPa"]
    df["scaffold"] = ["-".join(e for e, v in zip(ELEMENTS, row) if v > 0) for row in C]
    return df


def load_screening():
    """The 1000 screening candidates with element fractions."""
    ht = pd.read_excel(SCREEN_PATH, sheet_name="High_throughput")
    C = fractions(ht, ELEMENTS)
    for k, e in enumerate(ELEMENTS):
        ht[e] = C[:, k]
    return ht


def fractions(df, cols):
    C = df[cols].to_numpy(float)
    return C / C.sum(axis=1, keepdims=True)


def regular_solution_features(C):
    """[c_i (6), c_i*c_j (15)]: pure-element terms plus one interaction per pair."""
    return np.column_stack([C] + [C[:, i] * C[:, j] for i, j in PAIRS])


def config_entropy(C):
    """Ideal configurational entropy per atom, in eV/K."""
    return -KB_EV * np.sum(C * np.log(np.where(C > 0, C, 1.0)), axis=1)


def fit_bcc_energy(df):
    """Regular-solution fit of the SQS total energies (eV/atom).

    E = sum_i c_i E_i + sum_{i<j} c_i c_j W_ij. The E_i are the bcc pure-element
    energies extrapolated by the fit and the W_ij are bcc pair interactions, so
    E - sum_i c_i E_i is the bcc mixing enthalpy of each alloy (SQS scatter
    included). Returns (coef, standard errors, residual std).
    """
    F = regular_solution_features(df[ELEMENTS].to_numpy())
    y = df["E_total_eV_per_atom"].to_numpy()
    coef, *_ = np.linalg.lstsq(F, y, rcond=None)
    res = y - F @ coef
    s2 = res @ res / (len(y) - F.shape[1])
    se = np.sqrt(np.diag(s2 * np.linalg.inv(F.T @ F)))
    return coef, se, np.sqrt(s2)


def bcc_mixing_enthalpy(df, coef):
    """Per-alloy bcc mixing enthalpy (eV/atom) relative to the fitted bcc elements."""
    return df["E_total_eV_per_atom"].to_numpy() - df[ELEMENTS].to_numpy() @ coef[:6]


def pair_mixing_enthalpy(C, coef):
    """Regular-solution bcc mixing enthalpy (eV/atom) for any composition."""
    return regular_solution_features(C)[:, 6:] @ coef[6:]


def out_path(name):
    os.makedirs(OUT_DIR, exist_ok=True)
    return os.path.join(OUT_DIR, name)


# ── plotting style ────────────────────────────────────────────────
INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
SEQ_BLUE = LinearSegmentedColormap.from_list(
    "seq_blue", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
DIVERGING = LinearSegmentedColormap.from_list(
    "blue_gray_red", ["#184f95", "#3987e5", "#f0efec", "#e66767", "#a8302f"])

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.labelsize": 11,
    "axes.titlesize": 11, "axes.edgecolor": INK_2, "axes.labelcolor": INK,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight",
})
