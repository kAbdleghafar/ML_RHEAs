"""
xgbtrain_v3.py  —  MULTI-OUTPUT pipeline for elastic constants C11/C12/C44 (GPa)

Predicts all three constants jointly. Each learner (XGB, LGBM, CatBoost) is wrapped
in MultiOutputRegressor (one internal model per target), then mean-blended.
The test split and all CV folds are stratified on Mo_eq quantile bins.

Fixes vs v2:
  - dropna no longer nests TARGET in a list
  - all three learners handle the (n, 3) target via MultiOutputRegressor
  - SHAP computed per target from the per-target estimators
  - metrics, parity, residual plots done per constant + overall
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ------------------------------------------------------------------
# Figure fonts — enlarged for publication. Change the four numbers
# below to rescale every figure produced by this script.
# ------------------------------------------------------------------
FS_LABEL, FS_TICK, FS_TITLE, FS_LEGEND = 16, 14, 15, 12
plt.rcParams.update({
    "font.size":         FS_TICK,
    "axes.labelsize":    FS_LABEL,
    "axes.titlesize":    FS_TITLE,
    "xtick.labelsize":   FS_TICK,
    "ytick.labelsize":   FS_TICK,
    "legend.fontsize":   FS_LEGEND,
    "figure.titlesize":  FS_TITLE + 2,
    "axes.linewidth":    1.1,
    "xtick.major.width": 1.1,
    "ytick.major.width": 1.1,
})

def _enlarge_shap_fonts():
    """shap.summary_plot hard-codes some font sizes and ignores rcParams;
    call this after every summary_plot, before saving."""
    fig = plt.gcf()
    for a in fig.axes:
        a.tick_params(labelsize=FS_TICK)
        a.xaxis.label.set_size(FS_LABEL)
        a.yaxis.label.set_size(FS_LABEL)
        for lab in a.get_yticklabels():          # feature names
            lab.set_fontsize(FS_TICK)
    if len(fig.axes) > 1:                        # beeswarm colour bar
        cb = fig.axes[-1]
        cb.tick_params(labelsize=FS_TICK - 1)
        cb.yaxis.label.set_size(FS_LABEL - 1)

import shap
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

from sklearn.model_selection import (train_test_split, StratifiedKFold,
                                     RepeatedStratifiedKFold, cross_val_score)
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.multioutput import MultiOutputRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor

# ──────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────
DATA_PATH     = "data/C44_extended_2NN_network_descriptors.csv"
N_TRIALS_XGB  = 100
N_TRIALS_LGBM = 60
CV_FOLDS      = 5
SEED          = 42
STRAT_COL     = "Mo_eq"      # test split and all CV folds stratified on its quantile bins
N_STRAT_BINS  = 5

FEATURES      = ["VEC", "r_bar", "Xi_bar", "avg_T_m", "delta_r", "delta_Xi", "Mo_eq"]
TARGETS       = ["C11_GPa", "C12_GPa", "C44_GPa"]

def make_cat():
    """Fresh single-target CatBoost (wrapped per-target by MultiOutputRegressor)."""
    return CatBoostRegressor(iterations=1000, learning_rate=0.05, depth=5,
                             l2_leaf_reg=3, random_state=SEED, verbose=0)

# ──────────────────────────────────────────────
# A) Load
# ──────────────────────────────────────────────
df = pd.read_csv(DATA_PATH)
df.columns = df.columns.str.strip()

needed = FEATURES + TARGETS
missing = [c for c in needed if c not in df.columns]
if missing:
    raise KeyError(f"Missing columns in {DATA_PATH}: {missing}")

df = df.dropna(subset=needed).copy()           # flat list — no nesting
df = df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)

# ──────────────────────────────────────────────
# B) Enforce physical constraints by construction
# ──────────────────────────────────────────────
# Train on latent z (unconstrained); invert to guarantee:
#   C12 = exp(z1) > 0 ;  C11 = C12 + exp(z2) > C12 > 0 ;  C44 = exp(z3) > 0
LATENT_NAMES = ["log(C12)", "log(C11-C12)", "log(C44)"]
EPS = 1e-9

def to_latent(Y):
    """Y columns ordered [C11, C12, C44] -> latent [z1, z2, z3]."""
    Y = np.asarray(Y, float)
    C11, C12, C44 = Y[:, 0], Y[:, 1], Y[:, 2]
    return np.column_stack([np.log(C12), np.log(C11 - C12), np.log(C44)])

def from_latent(Z):
    """latent [z1, z2, z3] -> physical [C11, C12, C44] (constraints hold)."""
    Z = np.asarray(Z, float)
    C12 = np.exp(Z[:, 0])
    C11 = C12 + np.exp(Z[:, 1])
    C44 = np.exp(Z[:, 2])
    return np.column_stack([C11, C12, C44])

# drop training rows that violate the constraints (log domain requires them)
mask = (df["C11_GPa"] > df["C12_GPa"]) & (df["C12_GPa"] > 0) & (df["C44_GPa"] > 0)
n_bad = int((~mask).sum())
if n_bad:
    print(f"WARNING: dropping {n_bad} row(s) violating C11>C12>0, C44>0 "
          f"(cannot be represented in latent space).")
df = df[mask].reset_index(drop=True)

X = df[FEATURES]
y = df[TARGETS]

# Mo_eq quantile bins, so the test set and every CV fold span the full Mo_eq range
strata = pd.qcut(df[STRAT_COL], q=N_STRAT_BINS, labels=False, duplicates="drop").to_numpy()

X_train, X_test, y_train, y_test, s_train, s_test = train_test_split(
    X, y, strata, test_size=0.2, random_state=SEED, stratify=strata
)
Z_train = to_latent(y_train.values)      # what the models actually fit
Z_test  = to_latent(y_test.values)

# fixed stratified folds on the training set, shared by both Optuna studies
cv_splits = list(StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
                 .split(X_train, s_train))

# physical-space R² scorer: invert latent preds/targets before scoring
from sklearn.metrics import make_scorer
def _phys_r2(z_true, z_pred):
    return r2_score(from_latent(z_true), from_latent(z_pred),
                    multioutput="uniform_average")
phys_r2_scorer = make_scorer(_phys_r2, greater_is_better=True)

print(f"Dataset  : {len(df)} rows | {len(FEATURES)} features | "
      f"{len(TARGETS)} targets (constrained)")
print(f"Stratified on {STRAT_COL}: {strata.max() + 1} quantile bins | "
      f"train {np.bincount(s_train).tolist()}  test {np.bincount(s_test).tolist()}")

# ──────────────────────────────────────────────
# C) Optuna HPO — XGBoost (multi-output)
# ──────────────────────────────────────────────
print(f"\n=== Optuna HPO — XGBoost ({N_TRIALS_XGB} trials) ===")

def xgb_objective(trial):
    params = {
        "objective"        : "reg:squarederror",
        "n_estimators"     : trial.suggest_int("n_estimators", 200, 2000),
        "learning_rate"    : trial.suggest_float("learning_rate", 0.005, 0.15, log=True),
        "max_depth"        : trial.suggest_int("max_depth", 2, 7),
        "subsample"        : trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree" : trial.suggest_float("colsample_bytree", 0.4, 1.0),
        "min_child_weight" : trial.suggest_int("min_child_weight", 1, 10),
        "reg_alpha"        : trial.suggest_float("reg_alpha", 0.0, 5.0),
        "reg_lambda"       : trial.suggest_float("reg_lambda", 0.1, 10.0),
        "gamma"            : trial.suggest_float("gamma", 0.0, 2.0),
        "random_state"     : SEED,
        "n_jobs"           : 1,      # folds already run in parallel; nesting oversubscribes
    }
    model = MultiOutputRegressor(XGBRegressor(**params))
    scores = cross_val_score(model, X_train, Z_train, cv=cv_splits,
                             scoring=phys_r2_scorer, n_jobs=-1)   # r2 averaged over targets
    return scores.mean()

xgb_study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=SEED))
xgb_study.optimize(xgb_objective, n_trials=N_TRIALS_XGB, show_progress_bar=False)
best_xgb_params = {**xgb_study.best_params,
                   "objective": "reg:squarederror", "random_state": SEED, "n_jobs": -1}
print(f"  Best CV R² (avg over targets) = {xgb_study.best_value:.4f}")

# ──────────────────────────────────────────────
# D) Optuna HPO — LightGBM (multi-output)
# ──────────────────────────────────────────────
print(f"\n=== Optuna HPO — LightGBM ({N_TRIALS_LGBM} trials) ===")

def lgbm_objective(trial):
    params = {
        "n_estimators"     : trial.suggest_int("n_estimators", 200, 2000),
        "learning_rate"    : trial.suggest_float("learning_rate", 0.005, 0.15, log=True),
        "max_depth"        : trial.suggest_int("max_depth", 2, 7),
        "num_leaves"       : trial.suggest_int("num_leaves", 15, 127),
        "subsample"        : trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree" : trial.suggest_float("colsample_bytree", 0.4, 1.0),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 30),
        "reg_alpha"        : trial.suggest_float("reg_alpha", 0.0, 5.0),
        "reg_lambda"       : trial.suggest_float("reg_lambda", 0.1, 10.0),
        "random_state"     : SEED,
        "n_jobs"           : 1,      # folds already run in parallel; nesting oversubscribes
        "verbose"          : -1,
    }
    model = MultiOutputRegressor(LGBMRegressor(**params))
    scores = cross_val_score(model, X_train, Z_train, cv=cv_splits,
                             scoring=phys_r2_scorer, n_jobs=-1)
    return scores.mean()

lgbm_study = optuna.create_study(direction="maximize",
                                 sampler=optuna.samplers.TPESampler(seed=SEED))
lgbm_study.optimize(lgbm_objective, n_trials=N_TRIALS_LGBM, show_progress_bar=False)
best_lgbm_params = {**lgbm_study.best_params,
                    "random_state": SEED, "n_jobs": -1, "verbose": -1}
print(f"  Best CV R² (avg over targets) = {lgbm_study.best_value:.4f}")

# ──────────────────────────────────────────────
# E) Fit final models (each wrapped for multi-output)
# ──────────────────────────────────────────────
print("\n=== Training final models ===")
xgb_model  = MultiOutputRegressor(XGBRegressor(**best_xgb_params)).fit(X_train, Z_train)
lgbm_model = MultiOutputRegressor(LGBMRegressor(**best_lgbm_params)).fit(X_train, Z_train)
cat_model  = MultiOutputRegressor(make_cat()).fit(X_train, Z_train)

# ──────────────────────────────────────────────
# F) Predictions + ensemble; TRAIN & TEST R² per target, per model
# ──────────────────────────────────────────────
y_train_arr, y_test_arr = y_train.values, y_test.values

# train + test predictions for each model (predict latent -> invert to physical)
def pphys(model, Xin):
    return from_latent(model.predict(Xin))

tr_xgb,  y_xgb  = pphys(xgb_model, X_train),  pphys(xgb_model, X_test)
tr_lgbm, y_lgbm = pphys(lgbm_model, X_train), pphys(lgbm_model, X_test)
tr_cat,  y_cat  = pphys(cat_model, X_train),  pphys(cat_model, X_test)
tr_ens          = (tr_xgb + tr_lgbm + tr_cat) / 3.0
y_ens           = (y_xgb + y_lgbm + y_cat) / 3.0

MODELS = [
    ("XGBoost",  tr_xgb,  y_xgb),
    ("LightGBM", tr_lgbm, y_lgbm),
    ("CatBoost", tr_cat,  y_cat),
    ("Ensemble", tr_ens,  y_ens),
]

def raw(metric, yt, yp):
    return metric(yt, yp, multioutput="raw_values")

# tidy results table: one row per (model, target)
rows = []
for name, p_tr, p_te in MODELS:
    r2_tr   = raw(r2_score, y_train_arr, p_tr)
    r2_te   = raw(r2_score, y_test_arr,  p_te)
    mae_te  = raw(mean_absolute_error, y_test_arr, p_te)
    rmse_te = np.sqrt(raw(mean_squared_error, y_test_arr, p_te))
    for j, t in enumerate(TARGETS):
        rows.append({
            "Model": name, "Target": t,
            "R2_train": r2_tr[j], "R2_test": r2_te[j],
            "MAE_test": mae_te[j], "RMSE_test": rmse_te[j],
        })
results_df = pd.DataFrame(rows)

print("\n=== Train / Test R² per target (per model) ===")
for name, _, _ in MODELS:
    sub = results_df[results_df.Model == name]
    print(f"  {name}")
    for _, r in sub.iterrows():
        print(f"      {r.Target:<9} R²_train={r.R2_train:7.4f}  R²_test={r.R2_test:7.4f}  "
              f"MAE_test={r.MAE_test:7.3f}  RMSE_test={r.RMSE_test:7.3f}")
    print(f"      {'AVG':<9} R²_train={sub.R2_train.mean():7.4f}  R²_test={sub.R2_test.mean():7.4f}")

results_df.to_csv("results_train_test.csv", index=False)

# ──────────────────────────────────────────────
# G) Repeated K-Fold CV — per target, per model + ensemble
# ──────────────────────────────────────────────
print(f"\n=== Repeated stratified {CV_FOLDS}×3 CV ({STRAT_COL} bins) — R² per target (per model) ===")
rkf = RepeatedStratifiedKFold(n_splits=CV_FOLDS, n_repeats=3, random_state=SEED)
cv_acc = {name: [] for name in ["XGBoost", "LightGBM", "CatBoost", "Ensemble"]}

for tr_idx, val_idx in rkf.split(X, strata):
    X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
    Z_tr        = to_latent(y.iloc[tr_idx].values)
    y_val       = y.iloc[val_idx].values
    xm = MultiOutputRegressor(XGBRegressor(**best_xgb_params)).fit(X_tr, Z_tr)
    lm = MultiOutputRegressor(LGBMRegressor(**best_lgbm_params)).fit(X_tr, Z_tr)
    cm = MultiOutputRegressor(make_cat()).fit(X_tr, Z_tr)
    px, pl, pc = pphys(xm, X_val), pphys(lm, X_val), pphys(cm, X_val)
    pe = (px + pl + pc) / 3.0
    for name, p in [("XGBoost", px), ("LightGBM", pl), ("CatBoost", pc), ("Ensemble", pe)]:
        cv_acc[name].append(raw(r2_score, y_val, p))   # per-target R² this fold

# aggregate -> tidy CV table
cv_rows = []
for name, folds in cv_acc.items():
    arr = np.array(folds)                              # (n_folds, n_targets)
    for j, t in enumerate(TARGETS):
        cv_rows.append({"Model": name, "Target": t,
                        "CV_R2_mean": arr[:, j].mean(), "CV_R2_std": arr[:, j].std()})
    cv_rows.append({"Model": name, "Target": "AVG",
                    "CV_R2_mean": arr.mean(axis=1).mean(), "CV_R2_std": arr.mean(axis=1).std()})
cv_df = pd.DataFrame(cv_rows)

for name in cv_acc:
    print(f"  {name}")
    for _, r in cv_df[cv_df.Model == name].iterrows():
        print(f"      {r.Target:<9} R² = {r.CV_R2_mean:7.4f} ± {r.CV_R2_std:.4f}")

cv_df.to_csv("cv_r2_per_target.csv", index=False)

# kept for the boxplot in section I (ensemble per-target across folds + its average)
cv_r2_per = np.array(cv_acc["Ensemble"])               # (n_folds, n_targets)
cv_r2_avg = list(cv_r2_per.mean(axis=1))

# ──────────────────────────────────────────────
# H0) Verify constraints hold on all predictions
# ──────────────────────────────────────────────
def check_constraints(pred, label):
    C11, C12, C44 = pred[:, 0], pred[:, 1], pred[:, 2]
    ok = (C11 > C12).all() and (C12 > 0).all() and (C44 > 0).all()
    margin = (C11 - C12).min()
    print(f"  {label:<9} constraints satisfied: {ok}  (min C11-C12 = {margin:.4f})")

print("\n=== Constraint check (test predictions) ===")
for name, _, p in MODELS:
    check_constraints(p, name)

# ──────────────────────────────────────────────
# H) SHAP per LATENT target (XGB per-target estimators)
#    NB: models are trained on z = [log C12, log(C11-C12), log C44],
#    so SHAP explains the latent variables, not the raw constants.
# ──────────────────────────────────────────────
print("\n=== SHAP Feature Importance (per latent target, XGBoost) ===")
shap_table = {"feature": FEATURES}
shap_by_target = {}
for j, zname in enumerate(LATENT_NAMES):
    est = xgb_model.estimators_[j]               # single-output model for latent z_j
    sv  = shap.TreeExplainer(est).shap_values(X_test)   # (n, n_features)
    shap_by_target[zname] = sv
    shap_table[f"|SHAP|_{zname}"] = np.abs(sv).mean(axis=0)
shap_df = pd.DataFrame(shap_table)
shap_df["|SHAP|_avg"] = shap_df[[f"|SHAP|_{z}" for z in LATENT_NAMES]].mean(axis=1)
shap_df = shap_df.sort_values("|SHAP|_avg", ascending=False).reset_index(drop=True)
print(shap_df.to_string(index=False))
shap_df.to_csv("shap_importance_latent.csv", index=False)

# ──────────────────────────────────────────────
# I) Plots
# ──────────────────────────────────────────────
COLORS = {"xgb": "#1b6ca8", "lgbm": "#2ecc71", "cat": "#e74c3c", "ens": "#f39c12"}
preds_by_model = [("XGBoost", y_xgb, COLORS["xgb"]),
                  ("LightGBM", y_lgbm, COLORS["lgbm"]),
                  ("CatBoost", y_cat, COLORS["cat"]),
                  ("Ensemble", y_ens, COLORS["ens"])]

# --- 1. Parity: rows = constants, cols = models ---
fig, axes = plt.subplots(len(TARGETS), 4, figsize=(18, 4.2 * len(TARGETS)))
for i, t in enumerate(TARGETS):
    lo, hi = y_test_arr[:, i].min(), y_test_arr[:, i].max()
    for k, (mlabel, preds, color) in enumerate(preds_by_model):
        ax = axes[i, k]
        r2 = r2_score(y_test_arr[:, i], preds[:, i])
        ax.scatter(y_test_arr[:, i], preds[:, i], alpha=0.65, color=color,
                   edgecolors="white", linewidths=0.4, s=50)
        ax.plot([lo, hi], [lo, hi], "k--", lw=1.3)
        ax.set_xlabel(f"DFT {t}"); ax.set_ylabel(f"Pred {t}")
        ax.set_title(f"{mlabel} — {t}\nR²={r2:.3f}", fontweight="bold", fontsize=FS_TITLE - 1)
        ax.grid(True, alpha=0.3)
plt.suptitle("Parity Plots — per constant × model (Test Set)", fontweight="bold", y=1.005)
plt.tight_layout()
plt.savefig("parity_all_models.png", dpi=300, bbox_inches="tight")
plt.close()

# --- 2. Residuals (ensemble) per constant ---
fig, axes = plt.subplots(2, len(TARGETS), figsize=(5 * len(TARGETS), 9))
for i, t in enumerate(TARGETS):
    res = y_test_arr[:, i] - y_ens[:, i]
    axes[0, i].scatter(y_ens[:, i], res, alpha=0.65, color=COLORS["ens"],
                       edgecolors="white", linewidths=0.4, s=50)
    axes[0, i].axhline(0, color="black", lw=1.3, ls="--")
    axes[0, i].set_xlabel(f"Pred {t}"); axes[0, i].set_ylabel("Residual")
    axes[0, i].set_title(f"Residuals — {t}", fontweight="bold"); axes[0, i].grid(True, alpha=0.3)
    axes[1, i].hist(res, bins=20, color=COLORS["ens"], edgecolor="white", alpha=0.85)
    axes[1, i].axvline(0, color="black", lw=1.3, ls="--")
    axes[1, i].set_xlabel("Residual"); axes[1, i].set_ylabel("Count")
    axes[1, i].set_title(f"Distribution — {t}", fontweight="bold"); axes[1, i].grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("residuals_ensemble.png", dpi=300, bbox_inches="tight")
plt.close()

# --- 3. SHAP bar + beeswarm per latent target ---
def _safe(s):  # filename-safe label
    return s.replace("(", "").replace(")", "").replace("-", "m").replace(" ", "")

for zname in LATENT_NAMES:
    shap.summary_plot(shap_by_target[zname], features=X_test, feature_names=FEATURES,
                      plot_type="bar", max_display=15, show=False)
    plt.title(f"SHAP mean|value| — {zname}", fontweight="bold")
    _enlarge_shap_fonts(); plt.tight_layout(); plt.savefig(f"shap_bar_{_safe(zname)}.png", dpi=300, bbox_inches="tight"); plt.close()

    shap.summary_plot(shap_by_target[zname], features=X_test, feature_names=FEATURES,
                      plot_type="dot", max_display=15, show=False)
    plt.title(f"SHAP beeswarm — {zname}", fontweight="bold")
    _enlarge_shap_fonts(); plt.tight_layout(); plt.savefig(f"shap_beeswarm_{_safe(zname)}.png", dpi=300, bbox_inches="tight"); plt.close()

# --- 4. Grouped SHAP importance across the 3 latent targets ---
topk = shap_df.head(10)
xpos = np.arange(len(topk)); w = 0.25
plt.figure(figsize=(12, 6))
for off, zname in zip((-w, 0, w), LATENT_NAMES):
    plt.bar(xpos + off, topk[f"|SHAP|_{zname}"], width=w, label=zname)
plt.xticks(xpos, topk["feature"], rotation=45, ha="right")
plt.ylabel("mean |SHAP|"); plt.legend(); plt.title("Feature importance per latent target (top 10)",
                                                    fontweight="bold")
plt.grid(True, alpha=0.3, axis="y"); plt.tight_layout()
plt.savefig("shap_grouped.png", dpi=300, bbox_inches="tight"); plt.close()

# --- 5. Optuna history ---
fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
for ax, study, label, color in zip(axes, [xgb_study, lgbm_study],
                                   ["XGBoost", "LightGBM"], [COLORS["xgb"], COLORS["lgbm"]]):
    vals = [tr.value for tr in study.trials if tr.value is not None]
    ax.plot(vals, alpha=0.4, color=color, label="Trial R²")
    ax.plot(np.maximum.accumulate(vals), color=color, lw=2, label="Best so far")
    ax.set_xlabel("Trial"); ax.set_ylabel("CV R²")
    ax.set_title(f"Optuna History — {label}", fontweight="bold"); ax.legend(); ax.grid(True, alpha=0.3)
plt.tight_layout(); plt.savefig("optuna_history.png", dpi=300, bbox_inches="tight"); plt.close()

# --- 6. CV R² boxplot (per target + avg) ---
plt.figure(figsize=(8.5, 5.2))
box_data = [cv_r2_per[:, j] for j in range(len(TARGETS))] + [np.array(cv_r2_avg)]
plt.boxplot(box_data, patch_artist=True,
            boxprops=dict(facecolor=COLORS["ens"], alpha=0.6),
            medianprops=dict(color="black", lw=2))
plt.xticks(range(1, len(box_data) + 1), TARGETS + ["AVG"])   # boxplot(labels=) removed in matplotlib 3.11
plt.ylabel("R²"); plt.title("Ensemble — Repeated CV R²", fontweight="bold")
plt.grid(True, alpha=0.3, axis="y"); plt.tight_layout()
plt.savefig("cv_r2_boxplot.png", dpi=300, bbox_inches="tight"); plt.close()

print("\n=== All outputs saved ===")
for f in ["parity_all_models.png", "residuals_ensemble.png", "shap_grouped.png",
          "optuna_history.png", "cv_r2_boxplot.png"]:
    print("  " + f)
print("  shap_bar_<z>.png / shap_beeswarm_<z>.png  for each latent target z:",
      ", ".join(_safe(z) for z in LATENT_NAMES))