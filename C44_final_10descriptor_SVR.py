"""
Final ten-descriptor RBF-SVR decoder for C44
============================================

This script reproduces the final 252-alloy C44 decoder used for the
published equation:

    C44(z) = b + sum_k alpha_k exp[-gamma ||z - z_k||^2]

with:
    C       = 300
    gamma   = 0.05
    epsilon = 0.5 GPa

Important:
- The held-out-test model and the final published decoder are different fits.
- The published coefficients/support vectors are obtained by refitting the
  SVR on all 252 alloys after validation.
- Do not report the all-data fit as held-out-test performance.

Input:
    data/C44_extended_2NN_network_descriptors.csv

Outputs:
    C44_final_2NN_SVR.joblib
    C44_final_SVR_equation_parameters.xlsx
"""

import numpy as np
import pandas as pd
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error


# ============================================================
# 1. Settings
# ============================================================

DATA_FILE = "data/C44_extended_2NN_network_descriptors.csv"

FEATURES = [
    "ELF_mean",
    "Xi_bar",
    "VEC",
    "ELF_bond",
    "f_cov",
    "rho_bond",
    "ELF_2NN_mid_mean",
    "ELF_2NN_mid_std",
    "ELF_2NN_over_1NN",
    "ELF_2NN_axis_anisotropy",
]

TARGET = "C44_GPa"

C_SVR = 300.0
GAMMA = 0.05
EPSILON = 0.5


# ============================================================
# 2. Load data
# ============================================================

df = pd.read_csv(DATA_FILE)
df.columns = df.columns.astype(str).str.strip()

missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
if missing:
    raise ValueError(f"Missing required columns: {missing}")

X = df[FEATURES].to_numpy(dtype=float)
y = df[TARGET].to_numpy(dtype=float)

print(f"Number of alloys: {len(df)}")
print(f"Number of descriptors: {len(FEATURES)}")


# ============================================================
# 3. Fit the FINAL decoder on all 252 alloys
# ============================================================

scaler = StandardScaler()
Xz = scaler.fit_transform(X)

svr = SVR(
    kernel="rbf",
    C=C_SVR,
    gamma=GAMMA,
    epsilon=EPSILON,
)

svr.fit(Xz, y)

pred = svr.predict(Xz)

r2_fit = r2_score(y, pred)
mae_fit = mean_absolute_error(y, pred)
rmse_fit = np.sqrt(mean_squared_error(y, pred))

print("\n=== FINAL 252-ALLOY REFIT ===")
print(f"R² fit   = {r2_fit:.6f}")
print(f"MAE      = {mae_fit:.6f} GPa")
print(f"RMSE     = {rmse_fit:.6f} GPa")
print(f"Intercept b = {svr.intercept_[0]:.12f} GPa")
print(f"Support vectors = {svr.support_vectors_.shape[0]}")


# ============================================================
# 4. Explicit equation parameters
# ============================================================

# scikit-learn predicts:
#
# C44(z) = b + sum_k alpha_k * exp[-gamma ||z-z_k||^2]
#
# support_vectors_ are already in standardized descriptor space.
# dual_coef_[0,k] are the signed alpha_k coefficients.

alpha = svr.dual_coef_.ravel()
support_vectors_z = svr.support_vectors_

assert len(alpha) == support_vectors_z.shape[0]

print("\nEquation:")
print(
    f"C44(z) = {svr.intercept_[0]:.6f} + "
    f"sum_(k=1)^{len(alpha)} alpha_k "
    f"exp[-{GAMMA} * sum_(j=1)^10 (z_j-z_kj)^2]"
)


# ============================================================
# 5. Save complete model object
# ============================================================

model_bundle = {
    "features": FEATURES,
    "target": TARGET,
    "scaler": scaler,
    "svr": svr,
    "C": C_SVR,
    "gamma": GAMMA,
    "epsilon": EPSILON,
}

joblib.dump(model_bundle, "C44_final_2NN_SVR.joblib")


# ============================================================
# 6. Export all parameters needed to reconstruct the equation
# ============================================================

scaling_df = pd.DataFrame({
    "feature": FEATURES,
    "mean": scaler.mean_,
    "scale_std": scaler.scale_,
})

sv_df = pd.DataFrame(
    support_vectors_z,
    columns=[f"z_{f}" for f in FEATURES],
)
sv_df.insert(0, "alpha_k", alpha)
sv_df.insert(0, "support_vector_k", np.arange(1, len(alpha) + 1))

model_df = pd.DataFrame({
    "parameter": [
        "n_alloys",
        "n_descriptors",
        "C",
        "gamma",
        "epsilon_GPa",
        "intercept_b_GPa",
        "n_support_vectors",
        "all_data_fit_R2",
        "all_data_fit_MAE_GPa",
        "all_data_fit_RMSE_GPa",
    ],
    "value": [
        len(df),
        len(FEATURES),
        C_SVR,
        GAMMA,
        EPSILON,
        float(svr.intercept_[0]),
        len(alpha),
        r2_fit,
        mae_fit,
        rmse_fit,
    ],
})

support_rows = df.iloc[svr.support_].copy()
id_cols = [c for c in ["alloy", "id", "formula"] if c in support_rows.columns]
support_map_df = support_rows[id_cols].copy()
support_map_df.insert(0, "support_vector_k", np.arange(1, len(alpha) + 1))
support_map_df["original_row_index"] = svr.support_

with pd.ExcelWriter(
    "C44_final_SVR_equation_parameters.xlsx",
    engine="openpyxl"
) as writer:
    model_df.to_excel(writer, sheet_name="Model", index=False)
    scaling_df.to_excel(writer, sheet_name="Scaling", index=False)
    sv_df.to_excel(writer, sheet_name="SupportVectors", index=False)
    support_map_df.to_excel(writer, sheet_name="SupportVectorMap", index=False)


# ============================================================
# 7. Example prediction for a new alloy
# ============================================================

def predict_c44_from_descriptor_dict(descriptor_dict):
    """
    descriptor_dict must contain the same ten descriptors listed in FEATURES.
    Returns predicted C44 in GPa.
    """
    x_new = np.array(
        [[descriptor_dict[f] for f in FEATURES]],
        dtype=float,
    )
    z_new = scaler.transform(x_new)
    return float(svr.predict(z_new)[0])


print("\nSaved:")
print("  C44_final_2NN_SVR.joblib")
print("  C44_final_SVR_equation_parameters.xlsx")
