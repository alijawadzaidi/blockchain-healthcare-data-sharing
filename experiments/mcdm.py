"""AHP + entropy weighting and TOPSIS ranking of the six configurations on the MEASURED indicators.
Indicator values come from results/utility_summary.csv (logistic regression, mean of the two datasets;
LR is the only model that all six configurations support) and results/efficiency_*.csv.
AHP judgements below are ILLUSTRATIVE PLACEHOLDERS (importance scores 1-9 turned into a pairwise
matrix), not elicited from experts. No privacy-strength indicator is measured, so privacy is not scored."""
import numpy as np, pandas as pd, glob, json
CFG = ["encryption_only","k_anonymity_k5","dp_eps0.5","dp_eps1","dp_eps5","federated"]
LABEL = {"encryption_only":"Encryption + access control only","k_anonymity_k5":"k-anonymity (k=5)",
         "dp_eps0.5":"Input noise eps=0.5","dp_eps1":"Input noise eps=1","dp_eps5":"Input noise eps=5","federated":"Federated (FedAvg)"}
IND = ["accuracy","f1","auc","throughput","latency","gas","storage"]
COST = {"latency","gas","storage"}

u = pd.read_csv("results/utility_summary.csv")
u = u[u.model == "LR"].groupby("config")[["accuracy_mean","f1_mean","auc_mean"]].mean()
e = pd.concat([pd.read_csv(f) for f in glob.glob("results/efficiency_*.csv")]).groupby("config").median(numeric_only=True)
M = pd.DataFrame({"accuracy": u.accuracy_mean, "f1": u.f1_mean, "auc": u.auc_mean,
                  "throughput": e.throughput_rows_per_s, "latency": e.request_ms_median,
                  "gas": e.gas_total, "storage": e.storage_overhead_x}).loc[CFG][IND]
M.to_csv("results/indicator_matrix.csv")

def entropy_w(A):
    P = A / A.sum(0); k = 1 / np.log(len(A))
    E = -k * np.nansum(np.where(P > 0, P * np.log(P), 0), axis=0)
    d = 1 - E; return d / d.sum()

def ahp_w(scores):
    s = np.array(scores, float); A = s[:, None] / s[None, :]
    vals, vecs = np.linalg.eig(A); v = np.real(vecs[:, np.argmax(np.real(vals))]); return v / v.sum()

def topsis(A, w, cost):
    N = A / np.sqrt((A**2).sum(0)); V = N * w
    best = np.where(cost, V.min(0), V.max(0)); worst = np.where(cost, V.max(0), V.min(0))
    dp = np.sqrt(((V - best)**2).sum(1)); dn = np.sqrt(((V - worst)**2).sum(1)); return dn / (dp + dn)

cost = np.array([i in COST for i in IND]); A = M.values
PROFILES = {  # importance scores 1-9, order = IND. PLACEHOLDERS.
 "hospital (efficiency-led)":   [3,3,3,8,8,9,7],
 "researcher (utility-led)":    [9,8,9,3,3,2,2],
 "balanced (all equal)":        [5,5,5,5,5,5,5]}
we = entropy_w(A)
out = {"entropy_weights": dict(zip(IND, we.round(3)))}; rank_tab = {}
for name, sc in PROFILES.items():
    wa = ahp_w(sc); wc = wa * we; wc /= wc.sum()
    for lab, w in [("AHP only", wa), ("entropy only", we), ("AHP x entropy", wc)]:
        cc = topsis(A, w, cost)
        rank_tab[(name, lab)] = pd.Series(cc, index=CFG)
    out[name] = {"ahp": dict(zip(IND, wa.round(3))), "combined": dict(zip(IND, wc.round(3)))}
T = pd.DataFrame(rank_tab); T.to_csv("results/topsis_scores.csv")
R = T.rank(ascending=False).astype(int); R.to_csv("results/topsis_ranks.csv")
json.dump(out, open("results/weights.json", "w"), indent=1)
pd.set_option("display.width", 250)
print(M.round(3).to_string()); print(json.dumps(out, indent=1)); print(T.round(3).to_string()); print(R.to_string())
