import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import shap
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import joblib

# ============================================================
# 0) Settings
# ============================================================
excel_path    = "data/volume.xlsx"
batch_size    = 16
num_epochs    = 600
learning_rate = 1e-3
weight_decay  = 1e-4
p_drop        = 0.1
SEED          = 42
STRAT_COL     = "Mo_eq"       # test split and CV folds stratified on its quantile bins
N_STRAT_BINS  = 5

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

torch.manual_seed(SEED)
np.random.seed(SEED)

# ============================================================
# 1) Load data
# ============================================================
df = pd.read_excel(excel_path)
df = df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
df.columns = df.columns.astype(str).str.strip()

#df["volume"] = df["a(A)"] ** 3

BASE_FEATURES = ["Ti", "Zr", "Nb", "Mo", "Ta", "Hf"]
target_col   = [ "E_GPa" ]

feature_cols = BASE_FEATURES

X = df[feature_cols].values.astype(np.float32)
y = df[target_col].values.astype(np.float32).reshape(-1, 1)

print("Columns:", df.columns.tolist())
print(f"E range: {y.min():.1f} to {y.max():.1f}  mean: {y.mean():.2f}")
print(f"Total samples: {X.shape[0]}")

# ============================================================
# 2) Train / test split (stratified on Mo_eq quantile bins)
# ============================================================
strata = pd.qcut(df[STRAT_COL], q=N_STRAT_BINS, labels=False,
                 duplicates="drop").to_numpy()

(X_train, X_test,
 y_train, y_test,
 idx_train, idx_test) = train_test_split(
    X, y, df.index,
    test_size=0.2,
    random_state=SEED,
    stratify=strata,
)

df_train = df.loc[idx_train].reset_index(drop=True)
df_test  = df.loc[idx_test].reset_index(drop=True)

print(f"\nTrain: {len(X_train)}  Test: {len(X_test)}")
print(f"Stratified on {STRAT_COL}: {strata.max() + 1} quantile bins | "
      f"train {np.bincount(strata[idx_train]).tolist()}  "
      f"test {np.bincount(strata[idx_test]).tolist()}")

# ============================================================
# 3) Scale features and target (fit on TRAIN only)
# ============================================================
scaler_X = StandardScaler()
X_train_scaled = scaler_X.fit_transform(X_train)
X_test_scaled  = scaler_X.transform(X_test)

scaler_y = StandardScaler()
y_train_scaled = scaler_y.fit_transform(y_train)
y_test_scaled  = scaler_y.transform(y_test)

# ============================================================
# 4) PyTorch tensors and DataLoader
# ============================================================
X_train_t = torch.from_numpy(X_train_scaled).to(device)
y_train_t = torch.from_numpy(y_train_scaled).to(device)
X_test_t  = torch.from_numpy(X_test_scaled).to(device)
y_test_t  = torch.from_numpy(y_test_scaled).to(device)

train_loader = DataLoader(TensorDataset(X_train_t, y_train_t),
                          batch_size=batch_size, shuffle=True)

# ============================================================
# 5) Model
# ============================================================
class ElasticModulusMLP(nn.Module):
    def __init__(self, in_dim, p_drop):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 32), nn.LeakyReLU(), nn.Dropout(p_drop),
            nn.Linear(32, 16), nn.LeakyReLU(), nn.Dropout(p_drop),
            #nn.Linear(8, 4), nn.LeakyReLU(), nn.Dropout(p_drop),
            nn.Linear(16, 1),
        )
    def forward(self, x):
        return self.net(x)

model     = ElasticModulusMLP(in_dim=X_train.shape[1], p_drop=p_drop).to(device)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(),
                             lr=learning_rate, weight_decay=weight_decay)
print("\n", model)

# ============================================================
# 6) Training loop
# ============================================================
train_losses = []
for epoch in range(1, num_epochs + 1):
    model.train()
    running_loss = 0.0
    for bx, by in train_loader:
        pred = model(bx)
        loss = criterion(pred, by)
        optimizer.zero_grad(); loss.backward(); optimizer.step()
        running_loss += loss.item() * bx.size(0)
    epoch_loss = running_loss / X_train.shape[0]
    train_losses.append(epoch_loss)
    if epoch % 100 == 0 or epoch == 1:
        print(f"Epoch {epoch:4d}/{num_epochs}  Loss: {epoch_loss:.6f}")

# ============================================================
# 7) Performance metrics
# ============================================================
model.eval()
with torch.no_grad():
    y_train_pred = scaler_y.inverse_transform(
        model(X_train_t).cpu().numpy()).reshape(-1)
    y_test_pred  = scaler_y.inverse_transform(
        model(X_test_t).cpu().numpy()).reshape(-1)

y_train_true = y_train.reshape(-1)
y_test_true  = y_test.reshape(-1)

train_mae  = mean_absolute_error(y_train_true, y_train_pred)
train_rmse = np.sqrt(mean_squared_error(y_train_true, y_train_pred))
train_r2   = r2_score(y_train_true, y_train_pred)
test_mae   = mean_absolute_error(y_test_true, y_test_pred)
test_rmse  = np.sqrt(mean_squared_error(y_test_true, y_test_pred))
test_r2    = r2_score(y_test_true, y_test_pred)
rel_mae    = 100 * test_mae / np.mean(y_test_true)

print(f"\n=== Train  MAE={train_mae:.3f}  RMSE={train_rmse:.3f}  R²={train_r2:.4f}")
print(f"=== Test   MAE={test_mae:.3f}  RMSE={test_rmse:.3f}  R²={test_r2:.4f}  "
      f"RelMAE={rel_mae:.2f}%")

# ============================================================
# 8) Top-K error samples
# ============================================================
abs_err = np.abs(y_test_true - y_test_pred)
rel_err = 100 * abs_err / y_test_true
err_df  = df_test.copy()
err_df["E_true"]      = y_test_true
err_df["E_pred"]      = y_test_pred
err_df["Abs_err_GPa"] = abs_err
err_df["Rel_err_%"]   = rel_err
err_df = err_df.sort_values("Abs_err_GPa", ascending=False)
print("\n=== Top 5 test errors ===")
print(err_df[feature_cols + ["E_true","E_pred","Abs_err_GPa","Rel_err_%"]].head(5))

# ============================================================
# 9) 5-Fold Cross-Validation (stratified on Mo_eq quantile bins)
# ============================================================
print(f"\n=== Stratified 5-Fold Cross-Validation ({STRAT_COL} bins) ===")

def _train_one_fold(X, y, train_idx, val_idx, device, num_epochs_cv=1000):
    X_tr_all, X_va = X[train_idx], X[val_idx]
    y_tr_all, y_va = y[train_idx], y[val_idx]

    _scaler_X = StandardScaler()
    X_tr_s    = _scaler_X.fit_transform(X_tr_all)
    X_va_s    = _scaler_X.transform(X_va)

    _scaler_y = StandardScaler()
    y_tr_s    = _scaler_y.fit_transform(y_tr_all)

    X_tr_t = torch.from_numpy(X_tr_s.astype(np.float32)).to(device)
    y_tr_t = torch.from_numpy(y_tr_s.astype(np.float32)).to(device)
    X_va_t = torch.from_numpy(X_va_s.astype(np.float32)).to(device)

    dl = DataLoader(TensorDataset(X_tr_t, y_tr_t),
                    batch_size=batch_size, shuffle=True)

    _model = ElasticModulusMLP(X.shape[1], p_drop).to(device)
    _opt   = torch.optim.Adam(_model.parameters(),
                              lr=learning_rate, weight_decay=weight_decay)
    _crit  = nn.MSELoss()

    for _ in range(num_epochs_cv):
        _model.train()
        for bx, by in dl:
            p = _model(bx); l = _crit(p, by)
            _opt.zero_grad(); l.backward(); _opt.step()

    _model.eval()
    with torch.no_grad():
        yp = _scaler_y.inverse_transform(
            _model(X_va_t).cpu().numpy()).reshape(-1)
    yt = y_va.reshape(-1)
    return (mean_absolute_error(yt, yp),
            np.sqrt(mean_squared_error(yt, yp)),
            r2_score(yt, yp))

kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
cv_mae, cv_rmse, cv_r2 = [], [], []

for fold, (tr_idx, va_idx) in enumerate(kf.split(X, strata), start=1):
    m, r, r2 = _train_one_fold(X, y, tr_idx, va_idx, device)
    cv_mae.append(m); cv_rmse.append(r); cv_r2.append(r2)
    print(f"  Fold {fold}: MAE={m:.3f}  RMSE={r:.3f}  R²={r2:.4f}")

print(f"\n  CV MAE  = {np.mean(cv_mae):.3f} ± {np.std(cv_mae):.3f} GPa")
print(f"  CV RMSE = {np.mean(cv_rmse):.3f} ± {np.std(cv_rmse):.3f} GPa")
print(f"  CV R²   = {np.mean(cv_r2):.4f} ± {np.std(cv_r2):.4f}")
print(f"  Rel MAE = {100*np.mean(cv_mae)/np.mean(y.reshape(-1)):.2f}%")

# ============================================================
# 10) Feature importance — four methods
# ============================================================

def predict_gpa(X_scaled_np):
    """Wrapper: scaled input → GPa prediction."""
    t = torch.from_numpy(X_scaled_np.astype(np.float32)).to(device)
    model.eval()
    with torch.no_grad():
        return scaler_y.inverse_transform(model(t).cpu().numpy()).reshape(-1)

def rank_desc(arr):
    """1-based rank; rank 1 = most important."""
    order = np.argsort(arr)[::-1]
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(arr) + 1)
    return ranks

# ── Method 1: Permutation importance ────────────────────────────────────
print("\n=== Feature Importance: Permutation (test set, 30 repeats) ===")
baseline_mae = mean_absolute_error(y_test_true, predict_gpa(X_test_scaled))
n_repeats    = 30
rng          = np.random.default_rng(0)
perm_delta   = np.zeros((len(feature_cols), n_repeats))

for j in range(len(feature_cols)):
    for r in range(n_repeats):
        X_p       = X_test_scaled.copy()
        X_p[:, j] = rng.permutation(X_p[:, j])
        perm_delta[j, r] = (mean_absolute_error(y_test_true, predict_gpa(X_p))
                            - baseline_mae)

perm_mean = perm_delta.mean(axis=1)
perm_std  = perm_delta.std(axis=1)
perm_pct  = 100 * np.maximum(perm_mean, 0) / np.maximum(perm_mean, 0).sum()

perm_df = (pd.DataFrame({"feature"       : feature_cols,
                          "delta_MAE_GPa" : perm_mean,
                          "std"           : perm_std,
                          "importance_%"  : perm_pct})
           .sort_values("delta_MAE_GPa", ascending=False)
           .reset_index(drop=True))
print(f"  Baseline test MAE = {baseline_mae:.3f} GPa")
print(perm_df.to_string(index=False))

# ── Method 2: Gradient × Input saliency ─────────────────────────────────
print("\n=== Feature Importance: Gradient × Input (test set) ===")
model.eval()
X_grad = torch.from_numpy(X_test_scaled.astype(np.float32)).to(device)
X_grad.requires_grad_(True)
model(X_grad).sum().backward()
grad_x_input = (X_grad.grad * X_grad).detach().cpu().numpy()
saliency     = np.abs(grad_x_input).mean(axis=0)
saliency_pct = 100 * saliency / saliency.sum()

sal_df = (pd.DataFrame({"feature": feature_cols, "importance_%": saliency_pct})
          .sort_values("importance_%", ascending=False)
          .reset_index(drop=True))
print(sal_df.to_string(index=False))

# ── Method 3: Integrated Gradients ──────────────────────────────────────
print("\n=== Feature Importance: Integrated Gradients (test set, 100 steps) ===")

def integrated_gradients(model, X_input, steps=100):
    baseline   = np.zeros(X_input.shape[1], dtype=np.float32)
    baseline_t = torch.from_numpy(baseline).unsqueeze(0).to(device)
    input_t    = torch.from_numpy(X_input.astype(np.float32)).to(device)
    grad_sum   = torch.zeros_like(input_t)
    for alpha in torch.linspace(0, 1, steps).to(device):
        interp = (baseline_t + alpha * (input_t - baseline_t)).detach()
        interp.requires_grad_(True)
        model(interp).sum().backward()
        grad_sum += interp.grad.detach()
    ig   = (input_t - baseline_t) * (grad_sum / steps)
    attr = np.abs(ig.detach().cpu().numpy()).mean(axis=0)
    return 100 * attr / attr.sum()

model.eval()
ig_pct = integrated_gradients(model, X_test_scaled, steps=100)
ig_df  = (pd.DataFrame({"feature": feature_cols, "attribution_pct": ig_pct})
          .sort_values("attribution_pct", ascending=False)
          .reset_index(drop=True))
print(ig_df.to_string(index=False))

# ── Method 4: SHAP values (KernelExplainer) ─────────────────────────────
# For neural networks we use KernelExplainer with a summarised background.
# KernelExplainer is model-agnostic and satisfies the Shapley axioms exactly.
print("\n=== Feature Importance: SHAP (KernelExplainer, test set) ===")

background      = shap.kmeans(X_train_scaled, min(50, len(X_train_scaled)))
shap_explainer  = shap.KernelExplainer(predict_gpa, background)
shap_values     = shap_explainer.shap_values(X_test_scaled, nsamples=200)

shap_abs = np.abs(shap_values).mean(axis=0)
shap_pct = 100.0 * shap_abs / shap_abs.sum()

shap_df = (pd.DataFrame({
               "feature"        : feature_cols,
               "mean_|SHAP|_GPa": shap_abs,
               "importance_%"   : shap_pct,
           })
           .sort_values("importance_%", ascending=False)
           .reset_index(drop=True))
print(shap_df.to_string(index=False))

# ── SHAP bar plot ──────────────────────────────────────────────────────────
shap.summary_plot(
    shap_values,
    features=X_test_scaled,
    feature_names=feature_cols,
    plot_type="bar",
    show=False,
)
plt.title("MLP — SHAP Mean |Value| (GPa)", fontweight="bold")
plt.tight_layout()
plt.savefig("mlp_shap_bar.png", dpi=300, bbox_inches="tight")
plt.close()

# ── SHAP beeswarm plot ─────────────────────────────────────────────────────
shap.summary_plot(
    shap_values,
    features=X_test_scaled,
    feature_names=feature_cols,
    plot_type="dot",
    show=False,
)
plt.title("MLP — SHAP Beeswarm (test set)", fontweight="bold")
plt.tight_layout()
plt.savefig("mlp_shap_beeswarm.png", dpi=300, bbox_inches="tight")
plt.close()

# ── Consensus ranking (4 methods) ─────────────────────────────────────────
rank_perm = rank_desc(perm_mean)
rank_sal  = rank_desc(saliency)
rank_ig   = rank_desc(ig_pct)
rank_shap = rank_desc(shap_abs)
avg_rank  = (rank_perm + rank_sal + rank_ig + rank_shap) / 4.0

consensus_df = pd.DataFrame({
    "feature"   : feature_cols,
    "rank_perm" : rank_perm.astype(int),
    "rank_sal"  : rank_sal.astype(int),
    "rank_ig"   : rank_ig.astype(int),
    "rank_shap" : rank_shap.astype(int),
    "avg_rank"  : avg_rank,
    "perm_pct"  : perm_pct,
    "sal_pct"   : saliency_pct,
    "ig_pct"    : ig_pct,
    "shap_pct"  : shap_pct,
}).sort_values("avg_rank").reset_index(drop=True)

print("\n=== Consensus Ranking (Permutation / Grad×Input / IntGrad / SHAP) ===")
print(consensus_df[["feature","rank_perm","rank_sal","rank_ig","rank_shap","avg_rank"]]
      .to_string(index=False))

# ============================================================
# 11) Publication figure — 4 panels
# ============================================================
BLUE  = "#185FA5"; GREEN = "#1D9E75"; AMBER = "#BA7517"
RED   = "#E24B4A"; GRAY  = "#888780"

def _sorted_idx(arr, ascending=False):
    return np.argsort(arr) if ascending else np.argsort(arr)[::-1]

fig = plt.figure(figsize=(20, 14))
gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.48, wspace=0.42)
n   = len(feature_cols)

# Panel A — parity plot
ax0 = fig.add_subplot(gs[0, 0])
ax0.scatter(y_test_true, y_test_pred, s=35, alpha=0.75,
            color=BLUE, edgecolors="#0C447C", linewidths=0.4)
lim = [min(y_test_true.min(), y_test_pred.min()) - 5,
       max(y_test_true.max(), y_test_pred.max()) + 5]
ax0.plot(lim, lim, "k--", lw=1.2, label="Ideal")
ax0.set_xlabel("True E (GPa)", fontsize=11)
ax0.set_ylabel("Predicted E (GPa)", fontsize=11)
ax0.set_title(f"Parity plot\nR²={test_r2:.3f}  MAE={test_mae:.2f} GPa",
              fontsize=11, fontweight="bold")
ax0.legend(fontsize=9); ax0.grid(True, linestyle="--", alpha=0.4)

# Panel B — CV fold results
ax1 = fig.add_subplot(gs[0, 1])
folds = [f"Fold {i}" for i in range(1, 6)]
colors_cv = [GREEN if r2 >= np.mean(cv_r2) else RED for r2 in cv_r2]
bars = ax1.bar(folds, cv_r2, color=colors_cv, edgecolor="none", width=0.5)
ax1.axhline(np.mean(cv_r2), color=BLUE, lw=1.5, linestyle="--",
            label=f"Mean = {np.mean(cv_r2):.3f}")
ax1.fill_between(range(-1, 6),
                 np.mean(cv_r2) - np.std(cv_r2),
                 np.mean(cv_r2) + np.std(cv_r2),
                 color=BLUE, alpha=0.10, label=f"±1 std = {np.std(cv_r2):.3f}")
for bar, val in zip(bars, cv_r2):
    ax1.text(bar.get_x() + bar.get_width()/2, val + 0.005,
             f"{val:.3f}", ha="center", va="bottom", fontsize=9)
ax1.set_ylim(0, 1.05)
ax1.set_ylabel("R²", fontsize=11)
ax1.set_title("5-fold CV\nR² per fold", fontsize=11, fontweight="bold")
ax1.legend(fontsize=8.5); ax1.grid(True, axis="y", linestyle="--", alpha=0.4)

# Panel C — permutation importance (CHANGED gs[0, 2] -> gs[1, 0])
ax2 = fig.add_subplot(gs[1, 0])
idx_p    = _sorted_idx(perm_mean)
labels_p = [feature_cols[i] for i in idx_p]
vals_p   = perm_mean[idx_p]; stds_p = perm_std[idx_p]
colors_p = [RED if v > 0 else GRAY for v in vals_p]
ax2.barh(range(n), vals_p, xerr=stds_p,
         color=colors_p, edgecolor="none", height=0.6,
         error_kw=dict(ecolor="#555", capsize=3, lw=0.8))
ax2.set_yticks(range(n)); ax2.set_yticklabels(labels_p, fontsize=10)
ax2.axvline(0, color="#333", lw=0.8)
ax2.set_xlabel("ΔMAE (GPa)", fontsize=10)
ax2.set_title("Permutation importance\n(test set, 30 repeats)", fontsize=11, fontweight="bold")
ax2.grid(True, axis="x", linestyle="--", alpha=0.4); ax2.invert_yaxis()

# Panel D — consensus ranking (CHANGED gs[1, 2] -> gs[1, 1])
ax3 = fig.add_subplot(gs[1, 1])
cons_order   = np.argsort(avg_rank)
feat_ordered = [feature_cols[i] for i in cons_order]
palette = plt.cm.Blues(np.linspace(0.35, 0.85, n))[::-1]
ax3.barh(range(n), avg_rank[cons_order], color=palette, edgecolor="none", height=0.6)
ax3.set_xlim(n + 0.5, 0.5)
ax3.set_yticks(range(n)); ax3.set_yticklabels(feat_ordered, fontsize=10)
ax3.set_xlabel("Average rank  (1 = most important)", fontsize=10)
ax3.set_title("Consensus ranking\n(mean rank across 4 methods)", fontsize=11, fontweight="bold")
ax3.grid(True, axis="x", linestyle="--", alpha=0.4); ax3.invert_yaxis()

plt.savefig("mlp_results.png", dpi=600, bbox_inches="tight")
plt.savefig("mlp_results.pdf", bbox_inches="tight")
print("\nSaved: mlp_results.png / .pdf  |  mlp_shap_bar.png  |  mlp_shap_beeswarm.png")
plt.show()
# ============================================================
# 12) Save model and scalers
# ============================================================
torch.save(model.state_dict(), "elastic_mlp.pt")
joblib.dump(scaler_X, "scaler_X.pkl")
joblib.dump(scaler_y, "scaler_y.pkl")
print("Saved: elastic_mlp.pt  |  scaler_X.pkl  |  scaler_y.pkl")

# ============================================================
# 13) Predict the experimental validation set (sheet "Alloys")
# ------------------------------------------------------------
# Run this script once per target (C11_GPa / C12_GPa / C44_GPa,
# set in `target_col` above). Each run appends its predictions to
# alloys_predictions_mlp.csv; when all three constants are present
# the block computes E_VRH and compares with E_exp_GPa, split by
# Domain (in-domain vs extrapolation).
# ============================================================
import os

val_path = "data/data_3.xlsx"
pred_csv = "E_predictions_mlp.csv"

try:
    val = pd.read_excel(val_path, sheet_name="Exp_validation")
except FileNotFoundError:
    print(f"\n[Alloys prediction] {val_path} not found - skipping section 13.")
    val = None

if val is not None:
    val.columns = val.columns.astype(str).str.strip()
    val = val.rename(columns={"VEC_calc": "VEC"})

    missing = [c for c in feature_cols if c not in val.columns]
    if missing:
        print(f"\n[Alloys prediction] missing feature columns {missing} - skipping.")
    else:
        # keep identifiers where available
        id_cols = [c for c in ["Alloy", "Domain", "E_exp_GPa"] if c in val.columns]
        if "Alloy" not in val.columns:
            val["Alloy"] = [f"alloy_{i+1}" for i in range(len(val))]
            id_cols = ["Alloy"] + id_cols

        # Mo_eq must be filled (yellow column in the workbook)
        n_nan = int(val["Mo_eq"].isna().sum())
        if n_nan:
            print(f"\n[Alloys prediction] Mo_eq empty for {n_nan}/{len(val)} alloys "
                  f"- those rows are skipped (fill the yellow column).")
        val_ok = val.dropna(subset=feature_cols).reset_index(drop=True)

        if len(val_ok) == 0:
            print("[Alloys prediction] no complete rows to predict.")
        else:
            X_val = val_ok[feature_cols].values.astype(np.float32)
            X_val_scaled = scaler_X.transform(X_val)          # TRAIN scaler only
            X_val_t = torch.from_numpy(X_val_scaled).to(device)

            model.eval()
            with torch.no_grad():
                y_val_pred = scaler_y.inverse_transform(
                    model(X_val_t).cpu().numpy()).reshape(-1)

            tgt_name = target_col[0].replace("_GPa", "")      # e.g. 'C12'
            pred_col = f"{tgt_name}_pred_MLP"

            new = val_ok[["Alloy"] + [c for c in id_cols if c != "Alloy"]].copy()
            new[pred_col] = np.round(y_val_pred, 1)

            # merge with previous runs (other constants)
            if os.path.exists(pred_csv):
                acc = pd.read_csv(pred_csv)
                acc = acc.drop(columns=[pred_col], errors="ignore")
                acc = acc.merge(new[["Alloy", pred_col]], on="Alloy", how="outer")
                # refresh identifier columns if the accumulator lacked them
                for c in id_cols:
                    if c != "Alloy" and c not in acc.columns:
                        acc = acc.merge(new[["Alloy", c]], on="Alloy", how="left")
            else:
                acc = new
            acc.to_csv(pred_csv, index=False)
            print(f"\n[Alloys prediction] wrote {pred_col} for {len(new)} alloys "
                  f"-> {pred_csv}")

            # ---- if all three constants available: E_VRH + comparison ----
            need = ["C11_pred_MLP", "C12_pred_MLP", "C44_pred_MLP"]
            if all(c in acc.columns for c in need):
                sub = acc.dropna(subset=need).copy()
                C11, C12, C44 = (sub[c].values for c in need)
                B  = (C11 + 2*C12) / 3.0
                Gv = (C11 - C12 + 3*C44) / 5.0
                Gr = 5*(C11 - C12)*C44 / (4*C44 + 3*(C11 - C12))
                G  = 0.5*(Gv + Gr)
                sub["E_VRH_MLP"] = np.round(9*B*G / (3*B + G), 1)
                acc = acc.drop(columns=["E_VRH_MLP"], errors="ignore") \
                         .merge(sub[["Alloy", "E_VRH_MLP"]], on="Alloy", how="left")
                acc.to_csv(pred_csv, index=False)

                print("\n=== Experimental validation (MLP) ===")
                show = [c for c in ["Alloy", "Domain", "E_exp_GPa", "E_VRH_MLP"]
                        if c in acc.columns]
                print(acc[show + need].to_string(index=False))

                if "E_exp_GPa" in acc.columns:
                    comp = acc.dropna(subset=["E_exp_GPa", "E_VRH_MLP"])
                    doms = (comp["Domain"].astype(str).unique()
                            if "Domain" in comp.columns else ["all"])
                    for dom in doms:
                        d = (comp if dom == "all"
                             else comp[comp["Domain"] == dom])
                        if len(d) < 2:
                            continue
                        y, p = d["E_exp_GPa"].values, d["E_VRH_MLP"].values
                        mae  = np.abs(y - p).mean()
                        rmse = np.sqrt(((y - p)**2).mean())
                        print(f"[{dom}]  n={len(d)}  MAE={mae:.1f} GPa  "
                              f"RMSE={rmse:.1f} GPa")
                    print("NOTE: report in-domain and extrapolation separately; "
                          "R2 is uninformative on the narrow in-domain E range.")
            elif pred_col in need:                            # C11/C12/C44 run, E_VRH not complete yet
                have = [c for c in need if c in acc.columns]
                print(f"[Alloys prediction] have {have}; rerun the script with the "
                      f"remaining target(s) in `target_col` to complete E_VRH.")