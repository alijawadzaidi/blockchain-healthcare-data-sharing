"""Efficiency measurements of the end-to-end workflow per configuration on the LOCAL in-process EVM
(eth-tester). Workflow = prepare data under the configuration, protect it, run the consent/access
path, and obtain a trained logistic-regression model. A fixed random 250-row sample of the Pima dataset is used.
Numbers are for this simulated local setup only: not a public network, no network latency, no real
gas price. Gas is the EVM gas used by the contract calls (deterministic); times are wall-clock."""
import sys, time, json, statistics as st
sys.path.insert(0, "/downloads/prototype")
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from system import Demo
from common import *

REPEATS = int(__import__("os").environ.get("REPEATS", 3))
X, y, cols, cats = load_pima()
_idx = np.random.default_rng(0).choice(len(y), 250, replace=False)   # fixed 250-row sample (local VM is slow: ~0.2 s per record)
X, y = X[_idx], y[_idx]
n = len(y)
raw_bytes = len(pd.DataFrame(np.c_[X, y]).to_csv(index=False, header=False).encode())
ONCHAIN_BYTES_PER_RECORD = 3*32 + 32   # Record struct = 3 storage slots, plus 1 consent slot
ONCHAIN_BYTES_PER_UPDATE = 32          # one bytes32 per anchored model update
CFGS = ["encryption_only", "k_anonymity_k5", "dp_eps0.5", "dp_eps1", "dp_eps5", "federated"]
EPS = {"dp_eps0.5": 0.5, "dp_eps1": 1.0, "dp_eps5": 5.0}

def rec_dict(row, label): return {**{c: float(v) for c, v in zip(cols, row)}, "label": int(label)}

def run(cfg, seed):
    rng = np.random.default_rng(seed)
    d = Demo(); acc = d.w3.eth.accounts
    gas = {"setup": 0, "register": 0, "consent": 0, "request": 0, "anchor": 0}
    lat = []; off_bytes = 0; onchain = 0
    _orig = d._tx
    def _tx(fn, who):
        rc = _orig(fn, who); k = {"registerRecord": "register", "setConsent": "consent", "requestAccess": "request"}.get(fn.fn_name)
        if k: gas[k] += rc["gasUsed"]
        return rc
    d._tx = _tx
    t0 = time.perf_counter()
    for who, role in [(d.patient, "Patient"), (d.researcher, "Researcher")]:
        gas["setup"] += d.set_role(who, role)["gasUsed"]
    hospitals = acc[5:10]
    for h in [d.hospital] + hospitals: gas["setup"] += d.set_role(h, "Hospital")["gasUsed"]
    if cfg == "federated":
        sc = StandardScaler().fit(X); Xs = sc.transform(X)
        def on_update(r, ci, w):
            nonlocal off_bytes, onchain
            h = d.store.put({"round": r, "client": ci, "w": [float(v) for v in w]})
            off_bytes += len(d.store.raw_blob(h))
            t1 = time.perf_counter()
            gas["anchor"] += d.anchor_update(h, hospitals[ci])["gasUsed"]; onchain += ONCHAIN_BYTES_PER_UPDATE
            lat.append((time.perf_counter() - t1) * 1000)   # FL ledger latency = one anchoring tx
        fedavg_lr(Xs, y, seed=seed, on_update=on_update)
        released = n
    else:
        if cfg == "k_anonymity_k5":
            Xr, yr, _ = k_anonymise(X, y, cols, "pima", k=5)
        elif cfg in EPS:
            Xr, yr = dp_perturb(X, y, cats, EPS[cfg], rng)
        else:
            Xr, yr = X, y
        got = []
        for i in range(len(yr)):
            rec = rec_dict(Xr[i], yr[i])
            rid, h = d.register_record(rec)                      # encrypt + store + on-chain hash
            off_bytes += len(d.store.raw_blob(h)); onchain += ONCHAIN_BYTES_PER_RECORD
            d.set_consent(rid, d.researcher, True)
            t1 = time.perf_counter()
            out = d.retrieve(rid, d.researcher)                  # on-chain access request + decrypt
            lat.append((time.perf_counter() - t1) * 1000)
            got.append(out)
        Xg = np.array([[r[c] for c in cols] for r in got]); yg = np.array([r["label"] for r in got])
        sc = StandardScaler().fit(Xg)
        LogisticRegression(max_iter=2000).fit(sc.transform(Xg), yg)
        released = len(yr)
    total = time.perf_counter() - t0
    return dict(config=cfg, seed=seed, seconds=total, records_in=n, records_released=released,
                throughput_rows_per_s=n/total, gas_total=sum(gas.values()), **{f"gas_{k}": v for k, v in gas.items()},
                request_ms_median=(st.median(lat) if lat else float("nan")),
                request_ms_p95=(float(np.percentile(lat, 95)) if lat else float("nan")),
                offchain_bytes=off_bytes, onchain_bytes=onchain,
                storage_overhead_x=(off_bytes + onchain) / raw_bytes)

if __name__ == "__main__":
    cfgs = sys.argv[1:] or CFGS
    out = []
    for cfg in cfgs:
        for s in range(REPEATS):
            r = run(cfg, s); out.append(r); print(cfg, s, round(r["seconds"], 1), r["gas_total"], flush=True)
        pd.DataFrame(out).to_csv(f"results/efficiency_{'_'.join(cfgs)}.csv", index=False)
