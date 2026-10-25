# ML_RHEAs

Machine-learning models for refractory high-entropy alloys (RHEAs).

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

## Requirements

`numpy`, `pandas`, `openpyxl`, `scikit-learn`, `matplotlib`, `shap`, `joblib`, plus:

- `xgbtrain.py`: `xgboost`, `lightgbm`, `catboost`, `optuna`
- `MLPSOAP.py`: `torch`

## License

- Code (`*.py`): [MIT License](LICENSE)
- Data (`data/`): [Creative Commons Attribution 4.0 International (CC BY 4.0)](data/LICENSE)

Copyright (c) 2026 Khaled Ahmed Abdelghafar
