from system import Demo
from privacy import k_anonymity_generalise, laplace_noise_numeric
d = Demo()
short = lambda a: a[:6] + "..." + a[-4:]
print("PROTOTYPE DEMO (local, in-process EVM; synthetic data)\n")
print("Contract deployed at", short(d.c.address))
d.set_role(d.patient, "Patient"); d.set_role(d.hospital, "Hospital"); d.set_role(d.researcher, "Researcher")
print("Roles set: patient", short(d.patient), "| hospital", short(d.hospital), "| researcher", short(d.researcher))
rec = {"patient_id": "P-001", "age": 54, "zip": "226001", "diagnosis_code": "I10", "systolic_bp": 148}
rid, h = d.register_record(rec)
print(f"\n1. Hospital registers record #{rid}. On-chain: hash {h.hex()[:16]}... Off-chain: encrypted blob.")
print("   Blob contains plaintext diagnosis code?", b"I10" in d.store.raw_blob(h))
print("\n2. Researcher requests access with NO consent:")
print("   released data:", d.retrieve(rid, d.researcher))
print("\n3. Patient grants consent; researcher requests again (encryption only):")
d.set_consent(rid, d.researcher, True)
print("   released data:", d.retrieve(rid, d.researcher))
print("\n4. Privacy-configuration hooks (illustrative, synthetic toy rows, no measurements):")
print("   k-anonymity hook (age band + ZIP prefix; rows in groups under k=2 dropped):")
rows = [dict(rec, age=a) for a in (51, 54, 58)] + [dict(rec, age=23, zip="110001")]
for r in k_anonymity_generalise(rows, 2): print("    ", r)
print("   Laplace noise hook (eps=1) on systolic_bp:", laplace_noise_numeric([rec], "systolic_bp", 1.0, seed=7)[0]["systolic_bp"])
print("\n5. Patient revokes consent; researcher requests again:")
d.set_consent(rid, d.researcher, False)
print("   released data:", d.retrieve(rid, d.researcher))
print("\n6. Account with no role requests access:")
print("   released data:", d.retrieve(rid, d.outsider))
print("\n7. On-chain audit log (every request, granted or denied):")
for aid, r, who, g in d.audit_log(): print(f"   #{aid} record {r} by {short(who)} -> {'GRANTED' if g else 'DENIED'}")
