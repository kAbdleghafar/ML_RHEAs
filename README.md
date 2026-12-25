# ML_RHEAs

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25570723.svg)](https://doi.org/10.5281/zenodo.25570723)

Machine-learning models for refractory high-entropy alloys (RHEAs).

Data and code for the article ["DFT insights and physics-constrained machine learning for the elastic constants of BCC refractory high-entropy alloys"](https://doi.org/10.1016/j.mtla.2026.102987), *Materialia* (2026) 102987.

## Contents

| Path | Description |
|------|-------------|
| `VEC.py` | Computes composition-based descriptors for Ti–Zr–Nb–Mo–Ta–Hf–V–W–Cr alloys: mixing entropy S, VEC, mixing enthalpy H (Takeuchi–Inoue), Ω, atomic-size mismatch δr and mean radius, electronegativity mean and mismatch, mean melting point, and Bania Mo-equivalent (wt.%). These are the input features used by `xgbtrain.py`. Reads `data/data_3.xlsx` (sheet `High_throughput`) and writes `alloys_data.csv`. |
| `xgbtrain.py` | Multi-output gradient-boosting pipeline (XGBoost, LightGBM, CatBoost, mean-blended ensemble) that predicts the elastic constants C11/C12/C44 jointly. Trains in a latent space that guarantees C11 > C12 > 0 and C44 > 0, tunes XGBoost/LightGBM with Optuna, and reports repeated k-fold CV and per-target SHAP importance. The train/test split, the Optuna CV and the repeated CV are all stratified on Mo_eq quantile bins. Uses seven descriptors (VEC, r_bar, Xi_bar, avg_T_m, delta_r, delta_Xi, Mo_eq) from `data/C44_extended_2NN_network_descriptors.csv`. |
| `MLPSOAP.py` | PyTorch MLP that predicts Young's modulus E (GPa) from alloy composition (Ti, Zr, Nb, Mo, Ta, Hf). Includes 5-fold CV (train/test split and folds stratified on Mo_eq quantile bins), four feature-importance methods (permutation, gradient × input, integrated gradients, SHAP) with a consensus ranking, and E predictions for the experimental validation alloys (`E_predictions_mlp.csv`). Reads `data/volume.xlsx` (training) and `data/data_3.xlsx` (sheet `Exp_validation`). |
| `C44_final_10descriptor_SVR.py` | Final RBF-SVR decoder for C44 (C = 300, γ = 0.05, ε = 0.5 GPa) on ten descriptors (ELF, electronegativity, VEC, covalency, bond charge density and second-nearest-neighbour ELF features), refit on all 252 alloys to give the published equation C44(z) = b + Σ α_k exp(−γ‖z − z_k‖²). Reads `data/C44_extended_2NN_network_descriptors.csv` and writes `C44_final_2NN_SVR.joblib` and `C44_final_SVR_equation_parameters.xlsx` (scaling, support vectors and coefficients). The all-data fit is not a held-out test score. |
| `sigma_y.py` | Maresca–Curtin solid-solution strengthening model for the 300 K yield strength σ_y from the linear (Vegard) misfit volumes. Builds 2-objective (E, Pugh ratio G/B) and 3-objective (E, G/B, σ_y) Pareto fronts and a shortlist (σ_y > 1200 MPa, G/B < 0.35), reproducing the σ_y and 3-objective front in `pareto_updated.xlsx`. Reads `data/data_3.xlsx` (sheet `High_throughput`) and `data/volume_with_deltaV.xlsx` (sheet `screening_1000`) and writes `yield_strength_comparison.xlsx`. If the workbook also has `V_per_atom_MLP_comp` and `sum_c_dV2_MLP`, it repeats the analysis for the MLP route and compares the two. |
| `data/C44_extended_2NN_network_descriptors.csv` | 252 alloys with composition, DFT elastic constants (C11, C12, C44 and derived moduli), and electronic/structural descriptors, including ELF and charge-density features for first- and second-nearest-neighbour bonds. |
| `data/pareto_updated.xlsx` | 1000 screened Ti–Zr–Nb–Mo–Ta–Hf compositions with predicted E, Pugh ratio and σ_y, plus 2- and 3-objective Pareto-front flags. |
| `data/volume_with_deltaV.xlsx` | `screening_1000`: the 1000 screened compositions with the linear (Vegard) volume per atom, per-element misfit volumes ΔV_i = V_i − V, the misfit sum Σ c_i ΔV_i² (`sum_c_dV2_A6`, Å⁶) and the normalised misfit δ_V = √(Σ c_i ΔV_i²) / V (`delta_V`). `linear_fit`: the fitted element volumes V_i (Å³). The σ_y in `pareto_updated.xlsx` was computed from these misfit volumes. |
| `data/volume.xlsx` | 252 DFT alloys with composition, volume per atom, Fermi energy, elastic constants and moduli, and composition descriptors (training data for `MLPSOAP.py`). |
| `data/data_3.xlsx` | `DFT_dataset`: the same 252 DFT alloys and elastic constants as the CSV, which replaces it as the `xgbtrain.py` input. `High_throughput`: 1000 screened compositions with MLP and ensemble predictions of C11/C12/C44, B, G, E, Pugh and Cauchy ratios and Poisson's ratio, plus their means (input for `VEC.py` and `sigma_y.py`). `Exp_validation`: 21 experimental alloys labelled in-domain or extrapolation (input for `MLPSOAP.py`). |

### DFT analyses (`layer2/`)

Analyses of the 252 DFT calculations themselves, for C11, C12 and C44 and for the bulk modulus B and tetragonal shear modulus C′ = (C11 − C12)/2 that make up C11 and C12. Run from the repository root (e.g. `python layer2/elastic_maps.py`); outputs go to `results/layer2/`.

| Script | Description |
|------|-------------|
| `layer2/common.py` | Shared loading, descriptor sets, regular-solution features, bcc-energy fit and plot style. |
| `layer2/elastic_maps.py` | B, C′, C44, Zener ratio, Pugh ratio and Cauchy pressure against VEC; correlations of DFT electronic, structural and energetic quantities with B, C′ and C44, raw and controlled for VEC or composition; relaxed bond-length spread against nominal size mismatch. |
| `layer2/composition_model.py` | Regular-solution decomposition (six pure-element terms plus fifteen pair terms) of each elastic response and of the SQS total energies, with t-statistics and random, scaffold and leave-one-scaffold-out validation. Gives bcc pair interactions, per-alloy bcc mixing enthalpies for the DFT alloys and screening candidates, and the pair properties (size, valence and electronegativity mismatch) that track each response's interaction terms. With `data/pure_elements.csv` (pure-element energies computed with the same settings) it also gives the formation enthalpy relative to the ground-state elements. |
| `layer2/substitution_pairs.py` | All Mo → Zr substitution pairs (Ti, Nb, Ta and Hf fixed): changes in the elastic responses, electronic descriptors and bcc mixing enthalpy. |
| `layer2/dft_references.py` | Quantum ESPRESSO relaxations of the reference structures for the stability analysis: Ti, Zr and Hf in BCC, HCP and (Ti, Zr) ω, Nb, Mo and Ta in BCC, and the C15 Laves phases ZrMo₂ and HfMo₂ (PBEsol, PAW, 55/550 Ry, Gaussian smearing 0.009 Ry, the settings of the alloy calculations), written to `data/pure_elements.csv`. Needs `pw.x` and the pseudopotential files listed in its docstring. |
| `layer2/phase_stability.py` | Formation enthalpy of the BCC solution relative to the ground-state elements (fitted BCC mixing enthalpy plus elemental lattice stabilities) for the DFT alloys and the screening candidates, and the driving force for Laves (ZrMo₂, HfMo₂) formation at 0 K and an annealing temperature, as a phase-stability filter for the screening. Reads `data/pure_elements.csv`. |
| `layer2/sqs_scatter.py` | Configurational scatter of the elastic constants across independent SQS realizations: reads thermo_pw outputs (`<alloy>_<tag>.out`), reduces each full tensor to cubic C11, C12, C44 exactly as in the dataset (means of the equivalent components; `*_std` = their spread within the cell), adds the dataset value as the original realization and reports the scatter per alloy. |
| `layer2/dft_strength.py` | Maresca–Curtin edge-dislocation strength of the 252 DFT alloys from their DFT shear modulus, Poisson ratio and Vegard misfit volumes (no surrogate), and its relation to the volume misfit, the shear modulus and the Laves driving force. Run `layer2/phase_stability.py` first. |
| `layer2/information_test.py` | How well composition predicts each electronic descriptor, and nested cross-validated RBF-SVR comparisons of composition-only and composition + 2NN descriptor sets for every response, with a permutation control (`--n-perm`, default 100). |

### Machine-learning analyses for the revision (`layer1/`)

Run from the repository root; outputs go to `results/layer1/`.

| Script | Description |
|------|-------------|
| `layer1/mlp_variants.py` | The four network variants with identical architecture and training: (A) one network per constant, (B) one network with three outputs, (C) one network per latent component ln C12, ln(C11 − C12), ln C44, (D) one network with three latent outputs (the constrained model); plus metrics and Born-violation counts. |
| `layer1/ablation.py` | Factorial comparison of A–D over ten random 80:20 splits and five-fold cross-validation repeated three times, and the Born-violation counts of every prediction, including the 1000 screening candidates. |
| `layer1/ensemble.py` | Constrained gradient-boosted ensemble (XGBoost, LightGBM, CatBoost) with hyperparameters tuned once with Optuna and then held fixed. |
| `layer1/learning_curve.py` | Test error on a fixed 51-alloy test set against the number of training alloys (nested random subsets) for networks A and D and the ensemble. |
| `layer1/vec_dependence.py` | Partial-dependence, ICE and accumulated-local-effects curves of C44 against VEC for networks A and D and the ensemble, next to the DFT data. |
| `layer1/extract_stress_strain.py` | Extracts the (applied strain, relaxed stress) pairs of every strained calculation from thermo_pw elastic-constant outputs (`Alloy_N….out` or `elast_N.out`, plain or `.xz`), handling restarted runs. |
| `layer1/stress_model.py` | Network that learns the stress as a function of composition and strain, σ = σ0 − C(x)·ε, with C symmetric and positive definite (full Cholesky form) or cubic; compared with network D over ten random splits. Takes the CSV written by `extract_stress_strain.py`. |

### SQS configurational scatter (`data/sqs_scatter/`)

A second, independent SQS cell of five alloys computed with the dataset settings: Quantum ESPRESSO and thermo_pw inputs, compressed relaxation and elastic-constant outputs, the per-realization cubic constants (`sqs_realizations.csv`) and the pooled scatter (`pooled_scatter.csv`). See `data/sqs_scatter/README.md`; `layer2/sqs_scatter.py` reproduces the table.

### Strain–stress data (`data/stress_strain/`)

The applied strain and relaxed stress of all 24 strained calculations of each of the 252 thermo_pw elastic-constant runs (5,863 rows; some restarted runs lack a few strains). See `data/stress_strain/README.md`.

## Requirements

`numpy`, `pandas`, `openpyxl`, `scikit-learn`, `matplotlib`, `shap`, `joblib`, plus:

- `xgbtrain.py`: `xgboost`, `lightgbm`, `catboost`, `optuna`
- `MLPSOAP.py` and `layer1/`: `torch`
- `layer1/ensemble.py` and `layer1/learning_curve.py`: `xgboost`, `lightgbm`, `catboost`, `optuna`

## Citation

Please cite the article and the archived data and code:

- K. A. Abdelghafar, H. A. Aly, A. S. Hakeem and K. A. Askar, "DFT insights and physics-constrained machine learning for the elastic constants of BCC refractory high-entropy alloys", *Materialia* (2026) 102987, https://doi.org/10.1016/j.mtla.2026.102987.
- K. A. Abdelghafar, H. A. Aly, A. S. Hakeem and K. A. Askar, *ML_RHEAs: DFT elastic constants, strain–stress data and analysis code for 252 BCC Ti–Zr–Nb–Mo–Ta–Hf refractory high-entropy alloys*, Zenodo, https://doi.org/10.5281/zenodo.25570723 (all versions; v1.0.0: https://doi.org/10.5281/zenodo.25570724).

## License

- Code (`*.py`): [MIT License](LICENSE)
- Data (`data/`): [Creative Commons Attribution 4.0 International (CC BY 4.0)](data/LICENSE)

Copyright (c) 2026 Khaled Ahmed Abdelghafar
