"""
Neural-network variants for the factorial ablation (T1), the Born-violation count (T2)
and the learning curve (T3).

Four variants share the manuscript architecture (7-32-16-k, LeakyReLU, dropout 0.1),
optimizer (Adam, lr 1e-3, weight decay 1e-4), loss (MSE on standardized targets),
batch size 16, 800 epochs, features and split:

    A  one network per constant, physical targets C11, C12, C44
    B  one network, three outputs, physical targets
    C  one network per latent channel: ln C12, ln(C11 - C12), ln C44
    D  one network, three outputs, latent targets (the manuscript's constrained model)

C and D return C12 = exp(z1), C11 = C12 + exp(z2), C44 = exp(z3), so they satisfy
C11 > C12 > 0 and C44 > 0 by construction; A and B do not.
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

DATA = "data/C44_extended_2NN_network_descriptors.csv"
FEATURES = ["VEC", "r_bar", "Xi_bar", "avg_T_m", "delta_r", "delta_Xi", "Mo_eq"]
TARGETS = ["C11_GPa", "C12_GPa", "C44_GPa"]
VARIANTS = ["A", "B", "C", "D"]

torch.set_num_threads(1)


def load():
    d = pd.read_csv(DATA)
    return d, d[FEATURES].to_numpy(float), d[TARGETS].to_numpy(float)


def to_latent(Y):
    return np.column_stack([np.log(Y[:, 1]), np.log(Y[:, 0] - Y[:, 1]), np.log(Y[:, 2])])


def from_latent(Z):
    c12 = np.exp(Z[:, 0])
    return np.column_stack([c12 + np.exp(Z[:, 1]), c12, np.exp(Z[:, 2])])


class Net(nn.Module):
    def __init__(self, n_in, n_out, p=0.1):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(n_in, 32), nn.LeakyReLU(), nn.Dropout(p),
                               nn.Linear(32, 16), nn.LeakyReLU(), nn.Dropout(p),
                               nn.Linear(16, n_out))

    def forward(self, x):
        return self.f(x)


def _fit_net(X, T, seed, epochs=800, batch=16, lr=1e-3, wd=1e-4):
    """Train on standardized X, T (T: n x k); return a predict function in standardized units."""
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    net = Net(X.shape[1], T.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    Xt, Tt = torch.tensor(X, dtype=torch.float32), torch.tensor(T, dtype=torch.float32)
    n = len(Xt)
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            loss = ((net(Xt[idx]) - Tt[idx]) ** 2).mean()
            loss.backward()
            opt.step()
    net.eval()

    def predict(Xn):
        with torch.no_grad():
            return net(torch.tensor(Xn, dtype=torch.float32)).numpy()
    return predict


class Variant:
    """fit(X, Y) / predict(X) in physical units (GPa); scalers fitted on the training data only."""

    def __init__(self, kind, seed=42, epochs=800):
        self.kind, self.seed, self.epochs = kind, seed, epochs

    def fit(self, X, Y):
        self.xm, self.xs = X.mean(0), X.std(0)
        T = to_latent(Y) if self.kind in "CD" else Y
        self.tm, self.ts = T.mean(0), T.std(0)
        Xn, Tn = (X - self.xm) / self.xs, (T - self.tm) / self.ts
        if self.kind in "BD":   # one joint network
            self.nets = [_fit_net(Xn, Tn, self.seed, self.epochs)]
        else:                   # one network per column
            self.nets = [_fit_net(Xn, Tn[:, [j]], self.seed + 1000 * j, self.epochs) for j in range(3)]
        return self

    def predict(self, X):
        Xn = (X - self.xm) / self.xs
        Tn = np.hstack([f(Xn) for f in self.nets])
        T = Tn * self.ts + self.tm
        return from_latent(T) if self.kind in "CD" else T


def metrics(Y, P):
    out = {}
    for j, c in enumerate(["C11", "C12", "C44"]):
        e = P[:, j] - Y[:, j]
        out[f"R2_{c}"] = 1 - (e ** 2).sum() / ((Y[:, j] - Y[:, j].mean()) ** 2).sum()
        out[f"MAE_{c}"] = np.abs(e).mean()
        out[f"RMSE_{c}"] = np.sqrt((e ** 2).mean())
    return out


def born_violations(P):
    """Counts of predictions violating C11 > C12, C12 > 0, C44 > 0 (any = at least one)."""
    c11, c12, c44 = P.T
    bad = np.column_stack([c11 <= c12, c12 <= 0, c44 <= 0])
    return {"n": len(P), "C11<=C12": int(bad[:, 0].sum()), "C12<=0": int(bad[:, 1].sum()),
            "C44<=0": int(bad[:, 2].sum()), "any": int(bad.any(1).sum()),
            "min_C11-C12": float((c11 - c12).min()), "min_C44": float(c44.min())}
