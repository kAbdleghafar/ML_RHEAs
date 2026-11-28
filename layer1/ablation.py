"""
T1 factorial ablation (constraint vs multi-output) and T2 Born-violation counts.

Protocol
- Test-split part: for each seed s in SEEDS, a random 80:20 split (random_state=s) and
  network seed s; every variant A-D is trained on the same 201 alloys and scored on the
  same 51. Each trained model also predicts the 1000 screening candidates.
- CV part: 5-fold CV repeated 3 times (shuffled, random_state=42), network seed 42;
  pooled out-of-fold predictions per repeat.
Born violations (C11 <= C12, C12 <= 0, C44 <= 0) are counted for every prediction.

    python layer1/ablation.py            -> results/layer1/ablation_*.csv
"""

import os
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import RepeatedKFold, train_test_split

sys.path.insert(0, os.path.dirname(__file__))
from mlp_variants import FEATURES, VARIANTS, Variant, born_violations, load, metrics  # noqa: E402

SEEDS = range(10)
OUT = "results/layer1"


def screening_X():
    return pd.read_excel("data/data_3.xlsx", sheet_name="High_throughput")[FEATURES].to_numpy(float)


def split_job(kind, seed, X, Y, Xs):
    tr, te = train_test_split(np.arange(len(X)), test_size=0.2, random_state=seed)
    m = Variant(kind, seed).fit(X[tr], Y[tr])
    P, Ps = m.predict(X[te]), m.predict(Xs)
    row = {"variant": kind, "seed": seed, **metrics(Y[te], P)}
    v_te, v_s = born_violations(P), born_violations(Ps)
    row.update({f"test_{k}": v for k, v in v_te.items()})
    row.update({f"screen_{k}": v for k, v in v_s.items()})
    return row


def fold_job(kind, rep, fold, tr, te, X, Y):
    m = Variant(kind, 42).fit(X[tr], Y[tr])
    return kind, rep, fold, te, m.predict(X[te])


def main():
    os.makedirs(OUT, exist_ok=True)
    _, X, Y = load()
    Xs = screening_X()
    n_jobs = os.cpu_count()

    rows = Parallel(n_jobs=n_jobs)(delayed(split_job)(k, s, X, Y, Xs) for s in SEEDS for k in VARIANTS)
    split = pd.DataFrame(rows).sort_values(["variant", "seed"])
    split.to_csv(f"{OUT}/ablation_splits.csv", index=False)

    rkf = list(RepeatedKFold(n_splits=5, n_repeats=3, random_state=42).split(X))
    jobs = [(k, i // 5, i % 5, tr, te) for k in VARIANTS for i, (tr, te) in enumerate(rkf)]
    res = Parallel(n_jobs=n_jobs)(delayed(fold_job)(k, r, f, tr, te, X, Y) for k, r, f, tr, te in jobs)
    cv_rows = []
    for k in VARIANTS:
        for r in range(3):
            P = np.zeros_like(Y)
            for kind, rep, _, te, p in res:
                if kind == k and rep == r:
                    P[te] = p
            cv_rows.append({"variant": k, "repeat": r, **metrics(Y, P),
                            **{f"cv_{a}": b for a, b in born_violations(P).items()}})
    cv = pd.DataFrame(cv_rows)
    cv.to_csv(f"{OUT}/ablation_cv.csv", index=False)

    cols = [f"{m}_{c}" for m in ("R2", "MAE", "RMSE") for c in ("C11", "C12", "C44")]
    pd.set_option("display.width", 200)
    print("=== Test split, mean (sd) over", len(SEEDS), "seeds ===")
    print(split.groupby("variant")[cols].agg(["mean", "std"]).round(3).to_string())
    print("\n=== 5-fold CV x3, mean (sd) over repeats ===")
    print(cv.groupby("variant")[cols].agg(["mean", "std"]).round(3).to_string())
    print("\n=== Born violations (summed over seeds / repeats) ===")
    vc = ["test_any", "test_n", "screen_any", "screen_n"]
    v = split.groupby("variant")[vc].sum()
    v["test_min_C11-C12"] = split.groupby("variant")["test_min_C11-C12"].min()
    v["screen_min_C11-C12"] = split.groupby("variant")["screen_min_C11-C12"].min()
    v["screen_min_C44"] = split.groupby("variant")["screen_min_C44"].min()
    v = v.join(cv.groupby("variant")[["cv_any", "cv_n"]].sum())
    v["cv_min_C11-C12"] = cv.groupby("variant")["cv_min_C11-C12"].min()
    print(v.round(1).to_string())


if __name__ == "__main__":
    main()
