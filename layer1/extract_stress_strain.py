"""
Extract the (applied strain, relaxed stress) pairs from thermo_pw outputs
(what='scf_elastic_constants', ions relaxed at each strain).

For each strained calculation ("Doing work i / N") the applied 3x3 strain and the last
'total stress' block (kbar, i.e. the stress after ionic relaxation) are taken. Outputs that
contain several appended (restarted) runs are handled: for each work the block from the run in
which its relaxation converged is used.

    python layer1/extract_stress_strain.py OUT_DIR -o stress_strain.csv

OUT_DIR holds one output per alloy, named Alloy_N....out or elast_N.out (or .out.xz). One row per alloy and
strain: alloy, work, eps_xx ... eps_xy (Voigt, engineering shear 2*eps_ij), sig_xx ... sig_xy (kbar,
as printed by Quantum ESPRESSO), converged.
"""

import argparse
import glob
import lzma
import os
import re

import numpy as np
import pandas as pd

NUM = r"(-?\d+\.\d+)"
STRAIN = re.compile(r"Applying the following strain\s*\n" + (r"\s*\(\s*" + r",\s*".join([NUM] * 3) + r"\s*\)\s*\n") * 3)
STRESS = re.compile(r"total\s+stress.*\(kbar\).*\n" + (r"\s*" + r"\s+".join([NUM] * 6) + r"\s*\n") * 3)
VOIGT = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]


def read(path):
    op = lzma.open if path.endswith(".xz") else open
    with op(path, "rt", errors="replace") as f:
        return f.read()


def parse(text):
    parts = re.split(r"Doing work\s+(\d+)\s*/\s*(\d+)", text)
    found = {}
    for k in range(1, len(parts) - 2, 3):
        work, chunk = int(parts[k]), parts[k + 2]
        before = STRAIN.findall(parts[k - 1])          # the strain is printed just before "Doing work"
        s, t = (before[-1] if before else None), STRESS.findall(chunk)
        if not s or not t:
            continue                                   # e.g. 'Data found on file' after a restart
        conv = "bfgs converged" in chunk
        if work in found and found[work][2] and not conv:
            continue
        eps = np.array(s, float).reshape(3, 3)
        sig = np.array(t[-1], float).reshape(3, 6)[:, 3:]   # kbar columns of the last block
        found[work] = (eps, sig, conv)
    rows = []
    for work, (eps, sig, conv) in sorted(found.items()):
        e = [eps[i, j] * (1 if i == j else 2) for i, j in VOIGT]
        s = [sig[i, j] for i, j in VOIGT]
        rows.append([work] + e + s + [conv])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("-o", "--output", default="stress_strain.csv")
    a = ap.parse_args()
    cols = ["work", "e_xx", "e_yy", "e_zz", "e_yz", "e_xz", "e_xy",
            "s_xx", "s_yy", "s_zz", "s_yz", "s_xz", "s_xy", "converged"]
    out = []
    files = sorted(glob.glob(os.path.join(a.out_dir, "*.out")) + glob.glob(os.path.join(a.out_dir, "*.out.xz")))
    for path in files:
        m = re.match(r"(?:Alloy|elast)_0*(\d+)", os.path.basename(path))
        if not m:
            print("skipped (name):", path)
            continue
        name = f"Alloy_{int(m.group(1))}"
        rows = parse(read(path))
        if not rows:
            continue                                   # not an elastic-constant output (e.g. a relaxation)
        print(f"{name}: {len(rows)} strained calculations, {sum(r[-1] for r in rows)} converged")
        out += [[name] + r for r in rows]
    pd.DataFrame(out, columns=["alloy"] + cols).to_csv(a.output, index=False)
    print("written", a.output, len(out), "rows")


if __name__ == "__main__":
    main()
