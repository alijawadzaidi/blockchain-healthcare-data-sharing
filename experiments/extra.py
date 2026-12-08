"""Robustness/sanity checks requested in review (same CV protocol as utility.py):
 (a) noisy-input baseline with the LABEL left unperturbed (feature-only noise; eps split over features only);
 (b) larger epsilon values for context;
 (c) FedAvg sanity: IID vs label-skewed client partitions, agreement with the centralised LR (weights, predictions);
 (d) k-anonymity: how many held-out records fall in a QI group that survived suppression in training."""
import numpy as np, pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from common import *
def mets(y, p):
    yh = (p >= .5).astype(int); return dict(accuracy=accuracy_score(y, yh), f1=f1_score(y, yh), auc=roc_auc_score(y, p))
A, F, K = [], [], []
for ds, loader in DATASETS.items():
    X, y, cols, cats = loader()
    for fold, (tr, te) in enumerate(RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42).split(X, y)):
        rng = np.random.default_rng(1000 + fold)
        for eps in [0.5, 1, 5, 20, 100, 1000]:
            for lab in (True, False):
                if not lab and eps > 5: continue
                if lab and eps < 20: continue          # label-perturbed eps<=5 already in utility.py
                Xa, ya = dp_perturb(X[tr], y[tr], cats, eps, rng, perturb_label=lab)
                sc = StandardScaler().fit(Xa); m = LogisticRegression(max_iter=2000).fit(sc.transform(Xa), ya)
                A.append(dict(dataset=ds, eps=eps, label_perturbed=lab, **mets(y[te], m.predict_proba(sc.transform(X[te]))[:, 1])))
        sc = StandardScaler().fit(X[tr]); Xs, Xt = sc.transform(X[tr]), sc.transform(X[te])
        cen = LogisticRegression(max_iter=2000).fit(Xs, y[tr]); pc = cen.predict_proba(Xt)[:, 1]
        wc = np.r_[cen.coef_[0], cen.intercept_[0]]
        for part in ("iid", "label_skew"):
            w = fedavg_lr(Xs, y[tr], seed=fold, partition=part); pf = predict_lr(w, Xt)
            F.append(dict(dataset=ds, partition=part, weight_cosine=float(w @ wc / np.linalg.norm(w) / np.linalg.norm(wc)),
                          pred_agreement=float(((pf >= .5) == (pc >= .5)).mean()), **{k+"_fed": v for k, v in mets(y[te], pf).items()},
                          **{k+"_central": v for k, v in mets(y[te], pc).items()}))
        G = generalise(X[tr], cols, ds); idx = [cols.index(nm) for nm in QI[ds]]
        from collections import Counter
        c = Counter(map(tuple, G[:, idx])); surv = {k for k, v in c.items() if v >= 5}
        Gt = generalise(X[te], cols, ds)
        K.append(dict(dataset=ds, heldout_in_surviving_group=float(np.mean([tuple(r) in surv for r in Gt[:, idx]]))))
pd.DataFrame(A).groupby(["dataset", "label_perturbed", "eps"]).agg(["mean", "std"]).round(3).to_csv("results/dp_extra_LR.csv")
pd.DataFrame(F).groupby(["dataset", "partition"]).mean().round(3).to_csv("results/fedavg_sanity.csv")
pd.DataFrame(K).groupby("dataset").mean().round(3).to_csv("results/kanon_heldout.csv")
for f in ["dp_extra_LR", "fedavg_sanity", "kanon_heldout"]: print(f); print(pd.read_csv(f"results/{f}.csv").to_string())
