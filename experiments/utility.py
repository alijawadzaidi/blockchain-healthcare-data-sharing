"""Utility experiment: accuracy / F1 / AUC of three models under the six configurations.
5-fold stratified CV repeated 3 times (15 runs per cell). Seeds fixed."""
import numpy as np, pandas as pd, time, json
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from common import *

MODELS = {"LR": lambda s: LogisticRegression(max_iter=2000),
          "RF": lambda s: RandomForestClassifier(n_estimators=200, random_state=s, n_jobs=-1),
          "GB": lambda s: GradientBoostingClassifier(random_state=s)}
CONFIGS = ["encryption_only", "k_anonymity_k5", "dp_eps0.5", "dp_eps1", "dp_eps5", "federated"]
EPS = {"dp_eps0.5": 0.5, "dp_eps1": 1.0, "dp_eps5": 5.0}

def metrics(y, p):
    yh = (p >= 0.5).astype(int)
    return accuracy_score(y, yh), f1_score(y, yh), roc_auc_score(y, p)

rows, kinfo = [], []
for ds, loader in DATASETS.items():
    X, y, cols, cats = loader()
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42)
    for fold, (tr, te) in enumerate(rskf.split(X, y)):
        rng = np.random.default_rng(1000 + fold)
        Xtr, ytr, Xte, yte = X[tr], y[tr], X[te], y[te]
        # reference: no privacy step at all (encryption_only releases identical data after authorised decryption)
        for model in MODELS:
            for cfg in ["no_privacy_reference"] + CONFIGS:
                if cfg == "federated" and model != "LR":
                    continue                                   # RF/GB cannot be parameter-averaged
                Xa, ya, Xt = Xtr, ytr, Xte
                if cfg == "k_anonymity_k5":
                    Xa, ya, info = k_anonymise(Xtr, ytr, cols, ds, k=5)
                    Xt = generalise(Xte, cols, ds)
                    if model == "LR": kinfo.append(dict(dataset=ds, fold=fold, **info))
                elif cfg in EPS:
                    Xa, ya = dp_perturb(Xtr, ytr, cats, EPS[cfg], rng)
                if len(np.unique(ya)) < 2:
                    continue
                sc = StandardScaler().fit(Xa); Xa_s, Xt_s = sc.transform(Xa), sc.transform(Xt)
                if cfg == "federated":
                    w = fedavg_lr(Xa_s, ya, seed=fold); p = predict_lr(w, Xt_s)
                else:
                    m = MODELS[model](fold).fit(Xa_s, ya); p = m.predict_proba(Xt_s)[:, 1]
                a, f, u = metrics(yte, p)
                rows.append(dict(dataset=ds, model=model, config=cfg, fold=fold, accuracy=a, f1=f, auc=u))
df = pd.DataFrame(rows); df.to_csv("results/utility_runs.csv", index=False)
s = df.groupby(["dataset","model","config"])[["accuracy","f1","auc"]].agg(["mean","std"]).round(3)
s.columns = ["_".join(c) for c in s.columns]; s.to_csv("results/utility_summary.csv")
pd.DataFrame(kinfo).groupby("dataset").agg(kept_mean=("kept","mean"), of=("of","mean"), min_group_min=("min_group","min")).to_csv("results/kanon_info.csv")
print(s.to_string()); print(pd.read_csv("results/kanon_info.csv"))
