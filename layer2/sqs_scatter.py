"""
Configurational scatter of the elastic constants across independent SQS
realizations of the same composition.

Each thermo_pw output (what='scf_elastic_constants', relaxed ions) gives the
full 6x6 tensor of one SQS cell. It is reduced to cubic constants exactly as
in the dataset: C11 = mean(C11, C22, C33), C12 = mean of the six C12/C13/C23
components, C44 = mean(C44, C55, C66); the *_std values are the population
standard deviations of those components (non-cubicity within one cell).

Name the outputs <alloy>_<tag>.out, e.g. Alloy_150_1.out, Alloy_150_2.out;
the dataset value of each alloy is added as the original realization.
P0_kbar is the pressure of the unstrained cell (mean over the +/- strain pairs);
it should be within a few kbar of zero if the cell was relaxed at the same settings.

    python layer2/sqs_scatter.py path/to/*.out

Output: results/layer2/sqs_scatter.csv and a per-alloy summary.
"""

import argparse
import os
import re

import numpy as np
import pandas as pd

from common import DATA_PATH, out_path

# model C44 test MAE reported in the manuscript (constrained MLP and ensemble), GPa
MODEL_C44_MAE = (2.80, 3.64)


def read_tensor(path):
    """Last 'Elastic constants C_ij (kbar)' block of a thermo_pw output, in GPa."""
    text = open(path, errors="replace").read()
    blocks = re.findall(r"Elastic constants C_ij \(kbar\)\s*\n\s*i j=.*\n((?:\s*\d+(?:\s+-?\d+\.\d+){6}\s*\n){6})", text)
    if not blocks:
        raise ValueError(f"{path}: no elastic-constant tensor found")
    rows = [line.split()[1:] for line in blocks[-1].strip().split("\n")]
    return np.array(rows, float) / 10.0


def unstrained_pressure(path):
    """Pressure of the unstrained cell (kbar), as a check that the cell was relaxed at these settings.

    thermo_pw starts with a strained cell, so the first 'P=' is not the residual pressure.
    The strains come in +/- pairs, so the mean of the final pressure of every strained
    calculation equals the unstrained pressure to second order in the strain.
    Restarted runs (several thermo_pw runs appended to one file) are handled: for each
    strain the pressure is taken from the run in which its relaxation converged.
    NaN if not every strained calculation has a final pressure.
    """
    text = open(path, errors="replace").read()
    parts = re.split(r"Doing work\s+(\d+)\s*/\s*(\d+)", text)
    final, converged, total = {}, set(), None
    for k in range(1, len(parts) - 2, 3):
        work, total, chunk = int(parts[k]), int(parts[k + 1]), parts[k + 2]
        p = re.findall(r"P=\s*(-?\d+\.\d+)", chunk)
        if not p:
            continue  # e.g. 'Data found on file' after a restart
        if "bfgs converged" in chunk:
            final[work] = float(p[-1])
            converged.add(work)
        elif work not in converged:
            final[work] = float(p[-1])
    return float(np.mean(list(final.values()))) if total and len(final) == total else np.nan


def cubic(C):
    diag = np.diag(C)[:3]
    off = np.array([C[0, 1], C[1, 0], C[0, 2], C[2, 0], C[1, 2], C[2, 1]])
    shear = np.diag(C)[3:]
    c11, c12, c44 = diag.mean(), off.mean(), shear.mean()
    return {"C11": c11, "C12": c12, "C44": c44, "B": (c11 + 2 * c12) / 3, "Cprime": (c11 - c12) / 2,
            "C11_std": diag.std(), "C12_std": off.std(), "C44_std": shear.std()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outputs", nargs="+")
    args = ap.parse_args()
    ds = pd.read_csv(DATA_PATH).set_index("alloy")
    rows = []
    for path in args.outputs:
        m = re.match(r"(Alloy_\d+)_(.+)\.out$", os.path.basename(path))
        if not m:
            raise SystemExit(f"{path}: name must be <Alloy_N>_<tag>.out")
        rows.append({"alloy": m.group(1), "realization": m.group(2), **cubic(read_tensor(path)),
                     "P0_kbar": unstrained_pressure(path)})
    for alloy in sorted({r["alloy"] for r in rows}):
        r = ds.loc[alloy]
        rows.append({"alloy": alloy, "realization": "dataset", "C11": r.C11_GPa, "C12": r.C12_GPa, "C44": r.C44_GPa,
                     "B": (r.C11_GPa + 2 * r.C12_GPa) / 3, "Cprime": (r.C11_GPa - r.C12_GPa) / 2,
                     "C11_std": r.C11_std, "C12_std": r.C12_std, "C44_std": r.C44_std})
    df = pd.DataFrame(rows).sort_values(["alloy", "realization"])
    df.to_csv(out_path("sqs_scatter.csv"), index=False)
    pd.set_option("display.width", 160)
    print(df.round(2).to_string(index=False))
    off = df[df.P0_kbar.abs() > 3]
    if len(off):
        print(f"\nWARNING: unstrained pressure above 3 kbar (cell not relaxed at the elastic settings): "
              f"{', '.join(off.alloy + '_' + off.realization)}")
    print("\n=== Scatter across realizations (sample std, GPa; n = realizations) ===")
    cols = ["C11", "C12", "C44", "B", "Cprime"]
    summ = df.groupby("alloy").agg(n=("C44", "size"), **{f"{c}_std": (c, "std") for c in cols},
                                   **{f"{c}_range": (c, lambda x: x.max() - x.min()) for c in ["C44", "Cprime"]},
                                   mean_intracell_C44_std=("C44_std", "mean"))
    print(summ.round(2).to_string())
    print(f"\nmodel C44 test MAE for comparison: {MODEL_C44_MAE[0]}-{MODEL_C44_MAE[1]} GPa")


if __name__ == "__main__":
    main()
