"""Shared data loading and the six privacy configurations (preliminary study code).
Datasets: UCI Heart Disease (Cleveland) and Pima Indians Diabetes, both public."""
import numpy as np, pandas as pd
from pathlib import Path
D = Path(__file__).parent / "data"

HEART_COLS = ["age","sex","cp","trestbps","chol","fbs","restecg","thalach","exang","oldpeak","slope","ca","thal"]
PIMA_COLS = ["pregnancies","glucose","bp","skin","insulin","bmi","pedigree","age"]

def load_heart():
    d = pd.read_csv(D/"proc.cleveland.data", header=None, na_values="?")
    d.columns = HEART_COLS + ["target"]
    d["target"] = (d["target"] > 0).astype(int)          # presence of disease
    X = d[HEART_COLS].copy(); X = X.fillna(X.median())
    cats = ["sex","cp","fbs","restecg","exang","slope","ca","thal"]
    return X.values.astype(float), d["target"].values, HEART_COLS, [HEART_COLS.index(c) for c in cats]

def load_pima():
    d = pd.read_csv(D/"pima.csv", header=None); d.columns = PIMA_COLS + ["target"]
    X = d[PIMA_COLS].copy()
    for c in ["glucose","bp","skin","insulin","bmi"]:      # physiologically impossible zeros = missing
        X.loc[X[c] == 0, c] = np.nan
    X = X.fillna(X.median())
    return X.values.astype(float), d["target"].values, PIMA_COLS, []

DATASETS = {"heart": load_heart, "pima": load_pima}

# ---------- k-anonymity (quasi-identifier generalisation + suppression) ----------
QI = {"heart": {"age": 10, "trestbps": 20, "sex": None},
      "pima":  {"age": 10, "bmi": 5, "pregnancies": 3}}

def generalise(X, cols, ds):
    """Replace each quasi-identifier by the midpoint of its band. Returns new array."""
    G = X.copy()
    for name, width in QI[ds].items():
        if width is None: continue
        j = cols.index(name)
        lo = np.floor(X[:, j] / width) * width
        G[:, j] = lo + width / 2
    return G

def k_anonymise(Xtr, ytr, cols, ds, k=5):
    G = generalise(Xtr, cols, ds)
    idx = [cols.index(n) for n in QI[ds]]
    keys = [tuple(r) for r in G[:, idx]]
    from collections import Counter
    c = Counter(keys)
    keep = np.array([c[key] >= k for key in keys])
    kept_sizes = [c[key] for key, kp in zip(keys, keep) if kp]
    achieved = min(kept_sizes) if kept_sizes else 0
    return G[keep], ytr[keep], {"kept": int(keep.sum()), "of": len(keep), "min_group": int(achieved)}

# ---------- local differential privacy by input perturbation (Laplace / randomised response) ----------
def dp_perturb(Xtr, ytr, cats, eps, rng, bounds=None, perturb_label=True):
    """Each record is perturbed independently. Budget eps is split equally over the d features
    and the label (sequential composition). Continuous features: clip to public range then add
    Laplace(range/eps_j). Categorical features and label: k-ary randomised response.
    A simple research implementation, not an audited DP library."""
    n, d = Xtr.shape
    e_j = eps / (d + (1 if perturb_label else 0))
    lo = Xtr.min(0) if bounds is None else bounds[0]; hi = Xtr.max(0) if bounds is None else bounds[1]
    Z = Xtr.copy()
    for j in range(d):
        if j in cats:
            levels = np.unique(Xtr[:, j]); m = len(levels)
            p_keep = np.exp(e_j) / (np.exp(e_j) + m - 1)
            keep = rng.random(n) < p_keep
            other = np.array([rng.choice(levels[levels != v]) if m > 1 else v for v in Xtr[:, j]])
            Z[:, j] = np.where(keep, Xtr[:, j], other)
        else:
            Z[:, j] = np.clip(Xtr[:, j], lo[j], hi[j]) + rng.laplace(0, (hi[j]-lo[j]) / e_j, n)
    if not perturb_label: return Z, ytr
    p_keep = np.exp(e_j) / (np.exp(e_j) + 1)
    flip = rng.random(n) >= p_keep
    yz = np.where(flip, 1 - ytr, ytr)
    return Z, yz

# ---------- federated averaging for logistic regression ----------
def sigmoid(z): return 1 / (1 + np.exp(-np.clip(z, -30, 30)))

def fedavg_lr(Xtr, ytr, n_clients=5, rounds=30, local_epochs=5, lr=0.1, l2=1e-2, seed=0, on_update=None, partition="iid"):
    """Plain FedAvg. Inputs must already be standardised. Raw rows never leave a client;
    only weight vectors are sent. on_update(round, client, weights) lets the ledger anchor them."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(ytr))
    if partition == "label_skew": perm = perm[np.argsort(ytr[perm], kind="stable")]   # clients see mostly one class
    parts = np.array_split(perm, n_clients)
    d = Xtr.shape[1]; w = np.zeros(d + 1)
    for r in range(rounds):
        ws, ns = [], []
        for ci, p in enumerate(parts):
            wl = w.copy(); Xc = np.c_[Xtr[p], np.ones(len(p))]; yc = ytr[p]
            for _ in range(local_epochs):
                g = Xc.T @ (sigmoid(Xc @ wl) - yc) / len(p) + l2 * wl
                wl -= lr * g
            ws.append(wl); ns.append(len(p))
            if on_update: on_update(r, ci, wl)
        w = np.average(ws, axis=0, weights=ns)
    return w

def predict_lr(w, X): return sigmoid(np.c_[X, np.ones(len(X))] @ w)
