"""
Physics-constrained gradient-boosted ensemble (XGBoost + LightGBM + CatBoost, mean blend in
physical space, each trained on the latent targets) with hyperparameters tuned ONCE and then
held fixed, for the learning curve (T3) and the VEC dependence (T5).

Tuning follows xgbtrain.py (Optuna TPE, 100 XGBoost / 60 LightGBM trials, 5-fold CV R2 in
physical space, CatBoost at its fixed settings), but on the manuscript's random seed-42 split
and with plain shuffled folds. Parameters are cached in results/layer1/ensemble_params.json.
"""

import json
import os

import numpy as np
import optuna
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
from sklearn.multioutput import MultiOutputRegressor
from xgboost import XGBRegressor

from mlp_variants import from_latent, to_latent

PARAMS = "results/layer1/ensemble_params.json"
SEED = 42
optuna.logging.set_verbosity(optuna.logging.WARNING)


def _cv_r2(make, X, Z):
    s = []
    for tr, va in KFold(5, shuffle=True, random_state=SEED).split(X):
        m = MultiOutputRegressor(make()).fit(X[tr], Z[tr])
        s.append(r2_score(from_latent(Z[va]), from_latent(m.predict(X[va]))))
    return float(np.mean(s))


def tune(X, Y, n_xgb=100, n_lgbm=60):
    Z = to_latent(Y)

    def xgb_obj(t):
        p = dict(n_estimators=t.suggest_int("n_estimators", 200, 2000),
                 learning_rate=t.suggest_float("learning_rate", 0.005, 0.15, log=True),
                 max_depth=t.suggest_int("max_depth", 2, 7),
                 subsample=t.suggest_float("subsample", 0.5, 1.0),
                 colsample_bytree=t.suggest_float("colsample_bytree", 0.4, 1.0),
                 min_child_weight=t.suggest_int("min_child_weight", 1, 10),
                 reg_alpha=t.suggest_float("reg_alpha", 0.0, 5.0),
                 reg_lambda=t.suggest_float("reg_lambda", 0.1, 10.0),
                 gamma=t.suggest_float("gamma", 0.0, 2.0))
        return _cv_r2(lambda: XGBRegressor(**p, random_state=SEED, n_jobs=4), X, Z)

    def lgbm_obj(t):
        p = dict(n_estimators=t.suggest_int("n_estimators", 200, 2000),
                 learning_rate=t.suggest_float("learning_rate", 0.005, 0.15, log=True),
                 max_depth=t.suggest_int("max_depth", 2, 7),
                 num_leaves=t.suggest_int("num_leaves", 15, 127),
                 subsample=t.suggest_float("subsample", 0.5, 1.0),
                 colsample_bytree=t.suggest_float("colsample_bytree", 0.4, 1.0),
                 min_child_samples=t.suggest_int("min_child_samples", 5, 30),
                 reg_alpha=t.suggest_float("reg_alpha", 0.0, 5.0),
                 reg_lambda=t.suggest_float("reg_lambda", 0.1, 10.0))
        return _cv_r2(lambda: LGBMRegressor(**p, random_state=SEED, n_jobs=4, verbose=-1), X, Z)

    out = {}
    for name, obj, n in (("xgb", xgb_obj, n_xgb), ("lgbm", lgbm_obj, n_lgbm)):
        st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
        st.optimize(obj, n_trials=n)
        out[name] = st.best_params
        out[f"{name}_cv_r2"] = st.best_value
    os.makedirs(os.path.dirname(PARAMS), exist_ok=True)
    json.dump(out, open(PARAMS, "w"), indent=1)
    return out


def load_params():
    return json.load(open(PARAMS))


class Ensemble:
    def __init__(self, params, n_jobs=1):
        self.p, self.n_jobs = params, n_jobs

    def fit(self, X, Y):
        Z = to_latent(Y)
        self.models = [
            MultiOutputRegressor(XGBRegressor(**self.p["xgb"], random_state=SEED, n_jobs=self.n_jobs)).fit(X, Z),
            MultiOutputRegressor(LGBMRegressor(**self.p["lgbm"], random_state=SEED, n_jobs=self.n_jobs,
                                               verbose=-1)).fit(X, Z),
            MultiOutputRegressor(CatBoostRegressor(iterations=1000, learning_rate=0.05, depth=5, l2_leaf_reg=3,
                                                   random_state=SEED, verbose=0,
                                                   thread_count=self.n_jobs)).fit(X, Z),
        ]
        return self

    def predict(self, X):
        return np.mean([from_latent(m.predict(X)) for m in self.models], axis=0)
