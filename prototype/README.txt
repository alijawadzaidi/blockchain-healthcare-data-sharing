Proposed-design demo: consent, role-based access and audit logging (ICSMREAI_26_143)

What is real here
- HealthDataSharing.sol: a Solidity 0.8.20 contract (roles, record registry, patient consent, access requests that are always logged). Compiled with solc and run on a local in-process EVM (eth-tester / py-evm). It is NOT on any public network and Gas and timing were measured on this local VM only; see ../README.md.
- system.py: encrypted off-chain store (Fernet). Plaintext is released only if the on-chain access request is granted.
- test_system.py: 10 tests, all pass (includes anchorUpdate tests) (python3 -m unittest test_system -v).
- demo.py: scripted walkthrough with synthetic data; output saved in demo_output.txt / demo_output.png.

What is simulated or simplified
- One demo key held by the off-chain service. No real key management, no real hospital data, no identity verification.
- privacy.py has simple illustrative hooks for k-anonymity generalisation and Laplace noise on synthetic toy rows. They only illustrate where a configuration plugs in. The study's configurations, models, datasets, AHP/entropy weighting and TOPSIS are in ../experiments/ (see ../README.md).

Run: pip install web3 "eth-tester[py-evm]" py-solc-x cryptography ; python3 demo.py
