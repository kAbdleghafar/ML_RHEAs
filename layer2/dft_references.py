"""
Reference DFT energies for the stability analysis: the pure elements in BCC and
in their low-energy competing structures (HCP Ti, Zr, Hf; omega Ti and Zr) and
the C15 Laves phases ZrMo2 and HfMo2. Settings match the alloy dataset:
PBEsol, PSlibrary 1.0.0 PAW pseudopotentials, 55/550 Ry cutoffs and Gaussian
smearing of 0.009 Ry (the defaults; see the options).
Each structure is relaxed (vc-relax, symmetry kept) and its final energy is
appended to data/pure_elements.csv, which layer2/composition_model.py reads.

    python layer2/dft_references.py --pw /path/to/pw.x --pseudo-dir /path/to/upf [--np 4]

Pseudopotentials (pseudo-dir): the PSlibrary 1.0.0 PAW files of the alloy
dataset, i.e. Ti, Zr, Mo: *.pbesol-spn-kjpaw_psl.1.0.0.UPF, Ta:
Ta.pbesol-spfn-kjpaw_psl.1.0.0.UPF, and the PBE-generated Nb and Hf files
Nb.pbe-spn-kjpaw_psl.1.0.0.UPF and Hf.pbe-spn-kjpaw_psl.1.0.0.UPF. As in the
alloy calculations, the functional is set to PBEsol for all elements with
input_dft='pbesol' (required when files of different functionals are combined).
--only restricts the run to selected entries, e.g. --only Hf:bcc,Hf:hcp.
"""

import argparse
import csv
import os
import re
import subprocess

RY_TO_EV = 13.605693123
OUT_CSV = "data/pure_elements.csv"
PSEUDO = {"Ti": "Ti.pbesol-spn-kjpaw_psl.1.0.0.UPF", "Zr": "Zr.pbesol-spn-kjpaw_psl.1.0.0.UPF",
          "Nb": "Nb.pbe-spn-kjpaw_psl.1.0.0.UPF", "Mo": "Mo.pbesol-spn-kjpaw_psl.1.0.0.UPF",
          "Ta": "Ta.pbesol-spfn-kjpaw_psl.1.0.0.UPF", "Hf": "Hf.pbe-spn-kjpaw_psl.1.0.0.UPF"}
MASS = {"Ti": 47.867, "Zr": 91.224, "Nb": 92.906, "Mo": 95.95, "Ta": 180.948, "Hf": 178.49}
BOHR = 0.529177210903  # Angstrom

# (label, element(s), ibrav, celldm(1) [bohr], c/a, positions (crystal or alat), k-mesh)
HCP = [("1/3 2/3 1/4"), ("2/3 1/3 3/4")]
OMEGA = [("0 0 0"), ("1/3 2/3 1/2"), ("2/3 1/3 1/2")]
C15_A = ["0 0 0", "0.25 0.25 0.25"]
C15_B = ["0.625 0.625 0.625", "0.625 0.875 0.875", "0.875 0.625 0.875", "0.875 0.875 0.625"]
STRUCTURES = [
    ("Ti", "bcc", 3, 3.25 / BOHR, None, [("Ti", "0 0 0")], "crystal", (20, 20, 20)),
    ("Ti", "hcp", 4, 2.92 / BOHR, 1.58, [("Ti", p) for p in HCP], "crystal", (18, 18, 11)),
    ("Zr", "bcc", 3, 3.57 / BOHR, None, [("Zr", "0 0 0")], "crystal", (20, 20, 20)),
    ("Zr", "hcp", 4, 3.21 / BOHR, 1.60, [("Zr", p) for p in HCP], "crystal", (15, 15, 9)),
    ("Hf", "bcc", 3, 3.52 / BOHR, None, [("Hf", "0 0 0")], "crystal", (20, 20, 20)),
    ("Hf", "hcp", 4, 3.17 / BOHR, 1.58, [("Hf", p) for p in HCP], "crystal", (15, 15, 9)),
    ("Mo", "bcc", 3, 3.13 / BOHR, None, [("Mo", "0 0 0")], "crystal", (20, 20, 20)),
    ("ZrMo2", "C15", 2, 7.55 / BOHR, None, [("Zr", p) for p in C15_A] + [("Mo", p) for p in C15_B], "alat", (6, 6, 6)),
    ("HfMo2", "C15", 2, 7.50 / BOHR, None, [("Hf", p) for p in C15_A] + [("Mo", p) for p in C15_B], "alat", (6, 6, 6)),
    ("Ti", "omega", 4, 4.57 / BOHR, 0.62, [("Ti", p) for p in OMEGA], "crystal", (10, 10, 16)),
    ("Zr", "omega", 4, 5.03 / BOHR, 0.62, [("Zr", p) for p in OMEGA], "crystal", (10, 10, 16)),
    ("Ta", "bcc", 3, 3.29 / BOHR, None, [("Ta", "0 0 0")], "crystal", (20, 20, 20)),
    ("Nb", "bcc", 3, 3.29 / BOHR, None, [("Nb", "0 0 0")], "crystal", (20, 20, 20)),
]


def frac(s):
    return " ".join(f"{eval(x):.10f}" for x in s.split())


def write_input(label, struct, ibrav, a, ca, atoms, units, kpts, pseudo_dir, input_dft="pbesol",
                ecutwfc=55, ecutrho=550, smearing="gaussian", degauss=0.009):
    species = sorted({el for el, _ in atoms})
    celldm = f"celldm(1)={a:.6f}" + (f", celldm(3)={ca:.6f}" if ca else "")
    pos = "\n".join(f"{el} {frac(p) if units == 'crystal' else p}" for el, p in atoms)
    return f"""&control
  calculation='vc-relax', prefix='{label}_{struct}', pseudo_dir='{pseudo_dir}', outdir='./tmp',
  etot_conv_thr=1e-6, forc_conv_thr=1e-4
/
&system
  ibrav={ibrav}, {celldm}, nat={len(atoms)}, ntyp={len(species)}, ecutwfc={ecutwfc}, ecutrho={ecutrho},
  occupations='smearing', smearing='{smearing}', degauss={degauss}, input_dft='{input_dft}'
/
&electrons
  conv_thr=1e-10, mixing_beta=0.3
/
&ions
/
&cell
  cell_dofree='ibrav', press_conv_thr=0.2
/
ATOMIC_SPECIES
""" + "\n".join(f"{el} {MASS[el]} {PSEUDO[el]}" for el in species) + f"""
ATOMIC_POSITIONS {units}
{pos}
K_POINTS automatic
{kpts[0]} {kpts[1]} {kpts[2]} 0 0 0
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pw", required=True)
    ap.add_argument("--pseudo-dir", required=True)
    ap.add_argument("--np", type=int, default=4)
    ap.add_argument("--workdir", default="results/dft_references")
    ap.add_argument("--only", default="", help="comma-separated label:structure entries to run")
    ap.add_argument("--input-dft", default="pbesol")
    # numerical settings of the alloy dataset (thermo_pw/pw.x inputs of the SQS calculations)
    ap.add_argument("--ecutwfc", type=float, default=55)
    ap.add_argument("--ecutrho", type=float, default=550)
    ap.add_argument("--smearing", default="gaussian")
    ap.add_argument("--degauss", type=float, default=0.009)
    ap.add_argument("--out-csv", default=OUT_CSV)
    args = ap.parse_args()
    os.makedirs(args.workdir, exist_ok=True)
    done = set()
    if os.path.exists(args.out_csv):
        with open(args.out_csv) as f:
            done = {(r["element"], r["structure"]) for r in csv.DictReader(f)}
    for label, struct, ibrav, a, ca, atoms, units, kpts in STRUCTURES:
        if (label, struct) in done:
            continue
        if args.only and f"{label}:{struct}" not in args.only.split(","):
            continue
        stem = os.path.join(args.workdir, f"{label}_{struct}")
        with open(stem + ".in", "w") as f:
            f.write(write_input(label, struct, ibrav, a, ca, atoms, units, kpts, os.path.abspath(args.pseudo_dir), args.input_dft,
                                args.ecutwfc, args.ecutrho, args.smearing, args.degauss))
        cmd = ["mpirun", "--allow-run-as-root", "-x", "OMP_NUM_THREADS", "-x", "OPENBLAS_NUM_THREADS", "-np", str(args.np), args.pw, "-nk", str(args.np), "-in", f"{label}_{struct}.in"]
        with open(stem + ".out", "w") as out:
            env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}   # one thread per MPI rank
            subprocess.run(cmd, cwd=args.workdir, stdout=out, stderr=subprocess.STDOUT, check=True, env=env)
        text = open(stem + ".out").read()
        energies = re.findall(r"^!\s+total energy\s+=\s+(-?\d+\.\d+) Ry", text, re.M)
        alat = re.findall(r"lattice parameter \(alat\)\s+=\s+([\d.]+)", text)
        if "End final coordinates" not in text or not energies:
            raise RuntimeError(f"{label} {struct}: vc-relax did not finish, see {stem}.out")
        new_file = not os.path.exists(args.out_csv)
        with open(args.out_csv, "a", newline="") as f:
            w = csv.writer(f)
            if new_file:
                w.writerow(["element", "structure", "natoms", "E_Ry_cell", "E_eV_per_atom", "final_alat_bohr", "pseudopotentials"])
            w.writerow([label, struct, len(atoms), energies[-1], f"{float(energies[-1]) * RY_TO_EV / len(atoms):.6f}", alat[-1],
                        " ".join(PSEUDO[el] for el in sorted({el for el, _ in atoms}))])
        print(f"{label:6s} {struct:6s} E = {float(energies[-1]) * RY_TO_EV / len(atoms):.6f} eV/atom", flush=True)


if __name__ == "__main__":
    main()
