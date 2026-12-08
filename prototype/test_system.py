import unittest
from eth_tester.exceptions import TransactionFailed as ContractLogicError
from system import Demo
REC = {"patient_id": "P-001", "age": 54, "zip": "226001", "diagnosis_code": "I10", "systolic_bp": 148}

class T(unittest.TestCase):
    def setUp(self):
        d = Demo(); self.d = d
        d.set_role(d.patient, "Patient"); d.set_role(d.hospital, "Hospital"); d.set_role(d.researcher, "Researcher")
        self.rid, self.h = d.register_record(REC)
    def test_ciphertext_is_not_plaintext(self):
        self.assertNotIn(b"I10", self.d.store.raw_blob(self.h))
    def test_no_consent_denied_and_logged(self):
        self.assertIsNone(self.d.retrieve(self.rid, self.d.researcher))
        self.assertEqual([x[3] for x in self.d.audit_log()], [False])
    def test_consent_grants_then_revoke_denies(self):
        self.d.set_consent(self.rid, self.d.researcher, True)
        self.assertEqual(self.d.retrieve(self.rid, self.d.researcher)["diagnosis_code"], "I10")
        self.d.set_consent(self.rid, self.d.researcher, False)
        self.assertIsNone(self.d.retrieve(self.rid, self.d.researcher))
        self.assertEqual([x[3] for x in self.d.audit_log()], [True, False])
    def test_outsider_without_role_denied(self):
        self.d.set_consent(self.rid, self.d.researcher, True)
        self.assertIsNone(self.d.retrieve(self.rid, self.d.outsider))
    def test_only_patient_can_set_consent(self):
        with self.assertRaises(ContractLogicError):
            self.d.set_consent(self.rid, self.d.researcher, True, who=self.d.hospital)
    def test_only_hospital_registers(self):
        with self.assertRaises(ContractLogicError):
            self.d.register_record(REC, hospital=self.d.researcher)
    def test_only_admin_sets_roles(self):
        with self.assertRaises(ContractLogicError):
            self.d._tx(self.d.c.functions.setRole(self.d.outsider, 3), self.d.outsider)
    def test_privacy_hook(self):
        from privacy import k_anonymity_generalise, laplace_noise_numeric
        rows = [dict(REC, age=a) for a in (51, 54, 58)] + [dict(REC, age=23, zip="110001")]
        g = k_anonymity_generalise(rows, 2)
        self.assertEqual(len(g), 3); self.assertEqual(g[0]["age"], "50-59")
        n = laplace_noise_numeric([REC], "systolic_bp", 1.0, seed=1)
        self.assertNotEqual(n[0]["systolic_bp"], 148)
    def test_anchor_update_by_hospital(self):
        h = b"\x01" * 32
        self.d.anchor_update(h, self.d.hospital)
        self.assertEqual(self.d.c.functions.updateCount().call(), 1)
        self.assertEqual(self.d.c.functions.updateHash(1).call(), h)
        ev = self.d.c.events.UpdateAnchored().get_logs(from_block=0)
        self.assertEqual(len(ev), 1); self.assertEqual(ev[0]["args"]["hospital"], self.d.hospital)
    def test_anchor_update_rejected_for_non_hospital(self):
        for who in (self.d.researcher, self.d.patient, self.d.outsider):
            with self.assertRaises(ContractLogicError):
                self.d.anchor_update(b"\x02" * 32, who)
        self.assertEqual(self.d.c.functions.updateCount().call(), 0)
if __name__ == "__main__": unittest.main(verbosity=2)
