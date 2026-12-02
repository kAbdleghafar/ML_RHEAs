"""
Network that learns the DFT stress as a function of composition and applied strain.

    sigma(x, eps) = sigma0 - C(x) . eps          (Voigt, GPa; sign convention of Quantum ESPRESSO)

The network maps the seven composition descriptors x to the elastic tensor C. The residual stress
sigma0 of each SQS cell is not a function of composition; it is measured for each training alloy
from its own data (least-squares intercept) and subtracted, and the loss is on the remaining stress. Two forms of C:
  full  : C = s * L L^T with L lower triangular (21 outputs, positive diagonal), so C is symmetric
          and positive definite (the general Born condition) and may carry the non-cubic part of
          each SQS cell;
  cubic : C built from C12 = exp(z1), C11 = C12 + exp(z2), C44 = exp(z3) (the latent form of
          network D), so it is cubic and Born-stable.
Training data: the 24 (strain, relaxed stress) pairs per alloy from layer1/extract_stress_strain.py;
alloys with missing strains contribute the pairs they have. Same architecture and training as the
networks of layer1/mlp_variants.py.

Evaluation against the dataset constants on ten random 80:20 splits (seed = split seed), with
network D (layer1/mlp_variants.py) trained on the same split for comparison.

    python layer1/stress_model.py STRESS_CSV   -> results/layer1/stress_model_splits.csv
"""

import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from joblib import Parallel, delayed
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(__file__))
from mlp_variants import FEATURES, Variant, load, metrics  # noqa: E402

torch.set_num_threads(1)
E = ["e_xx", "e_yy", "e_zz", "e_yz", "e_xz", "e_xy"]
S = ["s_xx", "s_yy", "s_zz", "s_yz", "s_xz", "s_xy"]
SCALE = 100.0          # GPa, scale of L L^T
EPS_REF = 0.0075        # strain amplitude used to express the stress loss in units of C
TRI = torch.tril_indices(6, 6)


class StressNet(nn.Module):
    def __init__(self, kind, n_in=7, p=0.1):
        super().__init__()
        self.kind = kind
        n_out = 6 + (21 if kind == "full" else 3)
        self.f = nn.Sequential(nn.Linear(n_in, 32), nn.LeakyReLU(), nn.Dropout(p),
                               nn.Linear(32, 16), nn.LeakyReLU(), nn.Dropout(p), nn.Linear(16, n_out))

    def tensor(self, x):
        out = self.f(x)
        s0, z = out[:, :6] * 0.5, out[:, 6:]
        if self.kind == "full":
            L = torch.zeros(len(x), 6, 6)
            L[:, TRI[0], TRI[1]] = z
            d = torch.arange(6)
            L[:, d, d] = nn.functional.softplus(L[:, d, d] + 1.0) + 1e-3
            C = SCALE * L @ L.transpose(1, 2)
        else:
            c12 = torch.exp(z[:, 0] + 4.8)                  # offsets centre the outputs near typical values
            c11 = c12 + torch.exp(z[:, 1] + 4.5)
            c44 = torch.exp(z[:, 2] + 3.7)
            C = torch.zeros(len(x), 6, 6)
            for i in range(3):
                for j in range(3):
                    C[:, i, j] = c11 if i == j else c12
                C[:, 3 + i, 3 + i] = c44
        return s0, C


def cubic(C):
    c11 = np.mean([C[i, i] for i in range(3)])
    c12 = np.mean([C[i, j] for i in range(3) for j in range(3) if i != j])
    c44 = np.mean([C[i, i] for i in range(3, 6)])
    return c11, c12, c44


def entry_scale(rows, n_alloys, floor=5.0):
    """Spread (GPa) of each tensor entry C_ij across the training alloys, from per-alloy least squares."""
    ai, eps, sig = rows
    Cs = []
    for k in range(n_alloys):
        m = ai == k
        if m.sum() < 24:
            continue
        A = np.column_stack([np.ones(m.sum()), eps[m]])
        B, *_ = np.linalg.lstsq(A, sig[m], rcond=None)
        Cs.append(-B[1:].T)
    return np.maximum(np.std(Cs, axis=0), floor)


def remove_residual_stress(rows, n_alloys):
    """Subtract each alloy's residual stress sigma0 (least-squares intercept of its own strain-stress data).

    sigma0 is the residual stress of the particular SQS cell and is not a function of composition, so
    it is measured per alloy rather than predicted; alloys with fewer than 7 strains are dropped."""
    ai, eps, sig = rows
    keep, sig_c = np.zeros(len(ai), bool), sig.copy()
    for k in range(n_alloys):
        m = ai == k
        if m.sum() < 7:
            continue
        A = np.column_stack([np.ones(m.sum()), eps[m]])
        B, *_ = np.linalg.lstsq(A, sig[m], rcond=None)
        sig_c[m] = sig[m] - B[0]
        keep |= m
    return ai[keep], eps[keep], sig_c[keep]


def fit_stress_net(kind, Xa, rows, seed, epochs=800, batch=16, lr=1e-3, wd=1e-4):
    """Xa: standardized descriptors per alloy (n_alloys x 7); rows: (alloy index, strain, stress) arrays.

    Every strain of thermo_pw changes one Voigt component j, so the stress residual of row n in
    component i equals (C_pred - C_true)_ij * eps_j. Each residual is divided by |eps_j| times the
    spread of C_ij over the training alloys, which puts all tensor entries on the same footing
    (the analogue of standardizing the targets of network D)."""
    W = torch.tensor(entry_scale(rows, len(Xa)), dtype=torch.float32)
    rows = remove_residual_stress(rows, len(Xa))
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    net = StressNet(kind)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    Xt = torch.tensor(Xa, dtype=torch.float32)
    ai, eps, sig = (torch.tensor(r) for r in rows)
    eps, sig = eps.float(), sig.float()
    by_alloy = [torch.nonzero(ai == k).flatten() for k in range(len(Xa))]
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(len(Xa), generator=g)
        for i in range(0, len(Xa), batch):
            al = perm[i:i + batch]
            idx = torch.cat([by_alloy[k] for k in al.tolist()])
            if len(idx) == 0:
                continue
            s0, C = net.tensor(Xt[al])
            pos = {k: j for j, k in enumerate(al.tolist())}
            loc = torch.tensor([pos[k] for k in ai[idx].tolist()])
            e = eps[idx]
            j = e.abs().argmax(1)
            pred = -torch.einsum("nij,nj->ni", C[loc], e)
            res = (pred - sig[idx]) / (EPS_REF * W[:, j].T)
            loss = (res ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.eval()
    return net


def run_split(seed, kind, d, X, Y, ss):
    tr, te = train_test_split(np.arange(len(X)), test_size=0.2, random_state=seed)
    if kind == "D":
        P = Variant("D", seed).fit(X[tr], Y[tr]).predict(X[te])
        return {"model": "network D (constants)", "seed": seed, **metrics(Y[te], P)}
    xm, xs = X[tr].mean(0), X[tr].std(0)
    names = d.alloy.to_numpy()
    tr_names = {n: k for k, n in enumerate(names[tr])}
    sub = ss[ss.alloy.isin(tr_names)]
    rows = (sub.alloy.map(tr_names).to_numpy(), sub[E].to_numpy(), sub[S].to_numpy() / 10.0)   # kbar -> GPa
    net = fit_stress_net(kind, (X[tr] - xm) / xs, rows, seed)
    with torch.no_grad():
        s0, C = net.tensor(torch.tensor((X[te] - xm) / xs, dtype=torch.float32))
    C = C.numpy()
    P = np.array([cubic(c) for c in C])
    out = {"model": f"stress network ({kind})", "seed": seed, **metrics(Y[te], P)}
    # full-tensor and stress errors against the per-alloy least-squares tensor of the test alloys
    te_names = names[te]
    errs, serr = [], []
    for k, n in enumerate(te_names):
        h = ss[ss.alloy == n]
        if len(h) < 24:
            continue
        A = np.column_stack([np.ones(len(h)), h[E].values])
        B, *_ = np.linalg.lstsq(A, h[S].values / 10.0, rcond=None)
        Cref = -B[1:].T
        Cref = 0.5 * (Cref + Cref.T)
        errs.append(np.abs(C[k] - Cref)[np.triu_indices(6)].mean())
        pred = B[0] - h[E].values @ C[k].T
        serr.append(np.sqrt(((pred - h[S].values / 10.0) ** 2).mean()))
    out["tensor_MAE_21"] = float(np.mean(errs))
    out["stress_RMSE"] = float(np.mean(serr))
    return out


def main():
    d, X, Y = load()
    ss = pd.read_csv(sys.argv[1])
    num = d.alloy.str.extract(r"(\d+)")[0].astype(int)
    rename = dict(zip("Alloy_" + num.astype(str), d.alloy))      # 'Alloy_1' -> 'Alloy_01'
    ss["alloy"] = ss.alloy.map(lambda a: rename.get(a, a))
    ss = ss[ss.alloy.isin(set(d.alloy))]
    print("strain-stress pairs:", len(ss), "for", ss.alloy.nunique(), "alloys")
    jobs = [(s, k) for s in range(10) for k in ("D", "cubic", "full")]
    res = Parallel(n_jobs=os.cpu_count())(delayed(run_split)(s, k, d, X, Y, ss) for s, k in jobs)
    df = pd.DataFrame(res)
    os.makedirs("results/layer1", exist_ok=True)
    df.to_csv("results/layer1/stress_model_splits.csv", index=False)
    cols = ["R2_C11", "R2_C12", "R2_C44", "MAE_C11", "MAE_C12", "MAE_C44", "tensor_MAE_21", "stress_RMSE"]
    pd.set_option("display.width", 220)
    print(df.groupby("model")[[c for c in cols if c in df]].agg(["mean", "std"]).round(3).to_string())
    p = df.pivot(index="seed", columns="model", values="MAE_C44")
    for m in p.columns:
        if m != "network D (constants)":
            dlt = p[m] - p["network D (constants)"]
            print(f"{m}: C44 MAE minus network D = {dlt.mean():+.3f} ± {dlt.std():.3f} GPa, better in {(dlt < 0).sum()}/10")


if __name__ == "__main__":
    main()
