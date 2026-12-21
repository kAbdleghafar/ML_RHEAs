# Strain–stress data of the 252 DFT alloys

`stress_strain.csv` holds, for every strained calculation of the thermo_pw elastic-constant runs of the
dataset (`what='scf_elastic_constants'`, ions relaxed at each strain), the applied strain and the stress
after ionic relaxation. Each alloy has 24 strained calculations: strains of ±0.25% and ±0.75% along each
of the six independent strain components.

| Column | Meaning |
|---|---|
| `alloy` | alloy name, as in `data/C44_extended_2NN_network_descriptors.csv` |
| `work` | index of the strained calculation in the thermo_pw run (1–24) |
| `e_xx`, `e_yy`, `e_zz`, `e_yz`, `e_xz`, `e_xy` | applied strain in Voigt notation; the shear components are engineering strains (2ε_ij) |
| `s_xx`, `s_yy`, `s_zz`, `s_yz`, `s_xz`, `s_xy` | stress after ionic relaxation (kbar), in the sign convention printed by Quantum ESPRESSO, so that σ = σ0 − C·ε |
| `converged` | whether the output reports the ionic relaxation of that calculation as converged (`bfgs converged`) |

There are 5,863 rows for the 252 alloys. 238 alloys have all 24 strains. For 14 alloys some strains are
missing (Alloy_05, 11, 46, 60, 76, 96, 114, 123, 133, 141, 150, 159, 181, 194): their runs were restarted,
and thermo_pw does not print the stress again for strains read back from its restart files.

A least-squares fit of σ = σ0 − C·ε to the strains of each complete alloy, reduced to cubic constants as
in the dataset (C11 = mean of C11, C22, C33; C12 = mean of the six off-diagonal components; C44 = mean of
C44, C55, C66), reproduces the dataset values within 0.2 GPa. The stress is linear in strain at these
amplitudes: the fit residual is about 0.01 GPa.

The data were extracted with `layer1/extract_stress_strain.py`, and `layer1/stress_model.py` trains a
network on them.
