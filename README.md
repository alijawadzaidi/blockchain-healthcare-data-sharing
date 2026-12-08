# Blockchain-based healthcare data sharing: a privacy, utility and efficiency framework (preliminary prototype)

Code and experiments behind my oral presentation at ICSMREAI-2026 (Shri Mata Vaishno Devi University, Katra, Jammu, 27 Nov 2026, abstract ID ICSMREAI_26_143):
"Optimising Blockchain-Based Healthcare Data Sharing Through Machine Learning and MCDM: A Privacy-Utility-Efficiency Framework."

> **Status: preliminary.** Two small public datasets, a simulated local Ethereum VM, simulated federated clients and placeholder AHP weights. This is a proof of concept for a proposed framework, not a clinical, security or production evaluation.

## The idea in plain words
Hospitals hold patient data that researchers could use to train models, but sharing it raises privacy risks. Every privacy technique costs something: it can hurt model accuracy, or slow the system down. This project asks: given several ways to protect data, which one gives the best balance?

1. **Sharing layer (blockchain).** A Solidity smart contract records who may see what: roles, patient consent, and an audit log where every access request is logged. Records stay encrypted off-chain and are decrypted only after the contract grants access.
2. **Privacy options compared.** Encryption with access control only, k-anonymity (k=5), differential-privacy-style input noise (three noise levels), and federated learning (5 simulated hospitals).
3. **Measured on real public data.** Model accuracy, F1 and AUC (UCI Heart Disease and Pima Indians Diabetes), plus throughput, latency, gas cost and storage overhead from the local prototype.
4. **Ranking with MCDM.** Entropy weighting, AHP and TOPSIS combine those measurements into one ranking of the options.

## Main findings (preliminary)
- Federated learning ranked first, k-anonymity (k=5) second and encryption-only third in the TOPSIS ranking, the same under all three weighting profiles. The noise baselines ranked lowest (see experiments/results/topsis_ranks.csv). Part of this is workflow effects, since the options do not do the same ledger work.
- k-anonymity (k=5) cost very little accuracy; the noise baselines cut accuracy to near chance level in this setup.
- Federated results match centralised logistic regression closely, which is expected with few local steps on simulated clients and is not evidence about a real federation.
- No privacy-strength indicator was measured, so the ranking is not a privacy ranking. AHP weights are placeholders, not expert-elicited.

Read the limits below before quoting any number.

## Repository layout
```
prototype/     Solidity contract, off-chain encrypted store, demo, 10 unit tests
experiments/   utility, efficiency and MCDM scripts, public datasets, CSV results
requirements.txt
```

## Quick start
```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd prototype && python -m unittest test_system -v && python demo.py
```
Experiments: see "Run" in the detailed notes below. Needs internet on first run for the Solidity compiler (py-solc-x).

---

# Detailed technical notes

Everything here is preliminary, small-scale and reproducible on a laptop. It supports a conference talk on a proposed
framework. It is not a clinical, security or production evaluation.

### Layout
- prototype/: Solidity contract (HealthDataSharing.sol), off-chain encrypted store, demo, 10 unit tests.
- experiments/: utility.py, extra.py, efficiency.py, mcdm.py, common.py, data/, results/ (CSV outputs).

Setup: pip install web3 "eth-tester[py-evm]" py-solc-x cryptography scikit-learn pandas numpy python-docx
Run: cd prototype && python3 -m unittest test_system -v ; python3 demo.py
     cd experiments && python3 utility.py && python3 extra.py && python3 efficiency.py <config> ... && python3 mcdm.py
(efficiency.py takes about 50 s per run per configuration on one CPU; configs: encryption_only k_anonymity_k5 dp_eps0.5 dp_eps1 dp_eps5 federated.)

### What is real
- The contract runs on a local in-process EVM (eth-tester). Roles, patient consent, always-logged access requests, audit log,
  and anchorUpdate (a hospital logs the hash of an encrypted federated-learning update). Records are encrypted off-chain
  (Fernet, one demo key) and released only after an on-chain access grant. 10 tests pass.
- The utility results come from real public data: UCI Heart Disease (Cleveland, 303 rows, target = any disease, 6 missing values
  median-imputed) and Pima Indians Diabetes (768 rows, impossible zeros in glucose, BP, skin, insulin, BMI treated as missing and
  median-imputed). Pima file is a public mirror of the UCI/NIDDK data.

### Protocol (utility.py)
- Models: logistic regression, random forest (200 trees), gradient boosting (sklearn defaults). 5-fold stratified CV repeated 3 times
  (15 runs per cell, seeds fixed). All configurations are applied to the training fold only; scaling is fitted after the
  transformation on the training fold; the test fold is original data (k-anonymity: generalised with the same bands, not suppressed).
- encryption_only: encryption plus access control do not change the data a researcher receives after an authorised decrypt, so its
  utility equals the no-privacy reference by construction (identical numbers in the table).
- k_anonymity_k5: quasi-identifiers generalised to bands (Heart: age 10-year, resting BP 20 mmHg, sex; Pima: age 10-year, BMI 5, pregnancies 3 bands),
  then groups with fewer than 5 rows are suppressed. This gives k >= 5 on those attributes of the released training rows only, not on
  the whole record. Rows kept: about 83% (Heart) and 73% (Pima) of training rows (results/kanon_info.csv). About 79% (Heart) and 69% (Pima)
  of held-out rows fall in a group that survived suppression (results/kanon_heldout.csv).
- dp_eps*: INPUT-NOISE BASELINE, not a certified differential-privacy system. Continuous features: clip to the training-fold min/max
  (data-dependent, so not a private bound) then Laplace noise with scale range/eps_j. Categorical features and the label: k-ary randomised
  response. The budget eps is split equally across the d features and the label (sequential composition), so eps_j = eps/(d+1). The label
  is perturbed in the main table; results/dp_extra_LR.csv repeats LR with the label unperturbed (eps split over features only) and with larger eps.
- federated: FedAvg on logistic regression only (RF and GB cannot be parameter-averaged). 5 simulated clients on one machine, random equal
  split, 30 rounds, 5 local full-batch epochs, lr 0.1, L2 0.01. Compare with the centralised LR (same table). results/fedavg_sanity.csv:
  weight cosine to centralised LR 0.98 to 0.99, prediction agreement 97 to 99 percent, also with label-skewed clients. With few local steps FedAvg is close to
  centralised gradient descent, so near-identical metrics are expected and are not evidence about a real federation.

### Protocol (efficiency.py)
Fixed random 250-row sample of Pima. Workflow per configuration: prepare data, encrypt and store off-chain, register on-chain, patient consent,
researcher access request and decrypt, train LR (federated: 5 clients x 30 rounds, each update encrypted and anchored on-chain). 3 repeats, median.
- throughput = rows entering the workflow per second of total workflow time; latency = median time of one access request plus decrypt
  (federated: one anchoring transaction); gas = total EVM gas of the contract calls; storage overhead = (off-chain ciphertext bytes + modelled on-chain
  bytes) / raw CSV bytes, where on-chain bytes are 128 per record (4 storage slots) or 32 per update.
- Caveats: in-process VM, no network latency, no gas price, one CPU. The configurations do not do the same ledger work: k-anonymity releases fewer rows
  and federated learning anchors 150 small hashes instead of registering rows, so their lower gas and storage are workflow effects.
  Noise configurations store more bytes because noisy floats serialise longer.

### MCDM (mcdm.py)
Indicators actually measured: accuracy, F1, AUC (LR, mean over both datasets), throughput, latency, gas, storage overhead. Entropy weights from the 6 x 7 matrix.
AHP: importance scores 1 to 9 per profile (hospital-led, researcher-led, balanced) turned into a pairwise matrix. THESE ARE PLACEHOLDERS, not expert-elicited.
Combined weight = AHP x entropy, normalised. TOPSIS with vector normalisation. Ranks are the same under all three profiles (results/topsis_ranks.csv).
No privacy-strength indicator is measured, so patient privacy priority is not scored and the ranking is not a privacy ranking. The abstract mentions nine indicators
and names seven; only those seven are used.

### Utility results (mean ± SD over 15 runs)
| dataset | model | configuration | accuracy | F1 | AUC |
|---|---|---|---|---|---|
| heart | GB | dp_eps0.5 | 0.478 ± 0.134 | 0.389 ± 0.245 | 0.472 ± 0.230 |
| heart | GB | dp_eps1 | 0.496 ± 0.076 | 0.402 ± 0.225 | 0.491 ± 0.182 |
| heart | GB | dp_eps5 | 0.523 ± 0.089 | 0.391 ± 0.222 | 0.487 ± 0.158 |
| heart | GB | encryption_only | 0.807 ± 0.047 | 0.784 ± 0.054 | 0.878 ± 0.051 |
| heart | GB | k_anonymity_k5 | 0.792 ± 0.031 | 0.768 ± 0.044 | 0.864 ± 0.050 |
| heart | GB | no_privacy_reference | 0.807 ± 0.047 | 0.784 ± 0.054 | 0.878 ± 0.051 |
| heart | LR | dp_eps0.5 | 0.525 ± 0.104 | 0.464 ± 0.145 | 0.547 ± 0.156 |
| heart | LR | dp_eps1 | 0.531 ± 0.144 | 0.487 ± 0.159 | 0.538 ± 0.197 |
| heart | LR | dp_eps5 | 0.506 ± 0.143 | 0.489 ± 0.211 | 0.485 ± 0.204 |
| heart | LR | encryption_only | 0.843 ± 0.043 | 0.822 ± 0.051 | 0.909 ± 0.040 |
| heart | LR | federated | 0.845 ± 0.044 | 0.824 ± 0.053 | 0.909 ± 0.037 |
| heart | LR | k_anonymity_k5 | 0.835 ± 0.040 | 0.814 ± 0.050 | 0.899 ± 0.039 |
| heart | LR | no_privacy_reference | 0.843 ± 0.043 | 0.822 ± 0.051 | 0.909 ± 0.040 |
| heart | RF | dp_eps0.5 | 0.451 ± 0.110 | 0.458 ± 0.203 | 0.494 ± 0.201 |
| heart | RF | dp_eps1 | 0.476 ± 0.121 | 0.420 ± 0.219 | 0.454 ± 0.192 |
| heart | RF | dp_eps5 | 0.548 ± 0.115 | 0.469 ± 0.177 | 0.558 ± 0.156 |
| heart | RF | encryption_only | 0.834 ± 0.049 | 0.811 ± 0.063 | 0.908 ± 0.042 |
| heart | RF | k_anonymity_k5 | 0.826 ± 0.044 | 0.804 ± 0.056 | 0.898 ± 0.047 |
| heart | RF | no_privacy_reference | 0.834 ± 0.049 | 0.811 ± 0.063 | 0.908 ± 0.042 |
| pima | GB | dp_eps0.5 | 0.469 ± 0.154 | 0.301 ± 0.249 | 0.487 ± 0.066 |
| pima | GB | dp_eps1 | 0.481 ± 0.143 | 0.311 ± 0.242 | 0.502 ± 0.096 |
| pima | GB | dp_eps5 | 0.523 ± 0.125 | 0.293 ± 0.166 | 0.511 ± 0.083 |
| pima | GB | encryption_only | 0.760 ± 0.024 | 0.639 ± 0.036 | 0.830 ± 0.034 |
| pima | GB | k_anonymity_k5 | 0.752 ± 0.027 | 0.627 ± 0.039 | 0.811 ± 0.029 |
| pima | GB | no_privacy_reference | 0.760 ± 0.024 | 0.639 ± 0.036 | 0.830 ± 0.034 |
| pima | LR | dp_eps0.5 | 0.534 ± 0.149 | 0.187 ± 0.248 | 0.462 ± 0.186 |
| pima | LR | dp_eps1 | 0.591 ± 0.125 | 0.104 ± 0.214 | 0.626 ± 0.156 |
| pima | LR | dp_eps5 | 0.633 ± 0.078 | 0.024 ± 0.061 | 0.512 ± 0.185 |
| pima | LR | encryption_only | 0.765 ± 0.032 | 0.621 ± 0.057 | 0.836 ± 0.032 |
| pima | LR | federated | 0.765 ± 0.028 | 0.628 ± 0.049 | 0.836 ± 0.031 |
| pima | LR | k_anonymity_k5 | 0.766 ± 0.031 | 0.650 ± 0.042 | 0.832 ± 0.030 |
| pima | LR | no_privacy_reference | 0.765 ± 0.032 | 0.621 ± 0.057 | 0.836 ± 0.032 |
| pima | RF | dp_eps0.5 | 0.549 ± 0.141 | 0.200 ± 0.246 | 0.488 ± 0.167 |
| pima | RF | dp_eps1 | 0.541 ± 0.141 | 0.169 ± 0.214 | 0.479 ± 0.160 |
| pima | RF | dp_eps5 | 0.521 ± 0.124 | 0.257 ± 0.232 | 0.523 ± 0.091 |
| pima | RF | encryption_only | 0.762 ± 0.034 | 0.638 ± 0.053 | 0.826 ± 0.032 |
| pima | RF | k_anonymity_k5 | 0.757 ± 0.028 | 0.633 ± 0.044 | 0.821 ± 0.026 |
| pima | RF | no_privacy_reference | 0.762 ± 0.034 | 0.638 ± 0.053 | 0.826 ± 0.032 |
