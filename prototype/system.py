"""Local demo of the proposed design: Solidity contract on an in-process EVM (eth-tester),
Fernet-encrypted off-chain store, authorized retrieval only."""
import json, hashlib
from pathlib import Path
import solcx
from web3 import Web3, EthereumTesterProvider
from cryptography.fernet import Fernet

HERE = Path(__file__).parent

class OffChainStore:
    """Encrypted records. Simplification: one demo key held by this service."""
    def __init__(self):
        self._key = Fernet.generate_key(); self._f = Fernet(self._key); self._blobs = {}
    def put(self, record: dict) -> bytes:
        blob = self._f.encrypt(json.dumps(record).encode())
        h = hashlib.sha256(blob).digest(); self._blobs[h] = blob; return h
    def raw_blob(self, h): return self._blobs[h]
    def decrypt(self, h): return json.loads(self._f.decrypt(self._blobs[h]))

class Demo:
    ROLE = {"None": 0, "Patient": 1, "Hospital": 2, "Researcher": 3}
    def __init__(self):
        solcx.install_solc("0.8.20", show_progress=False)
        out = solcx.compile_files([str(HERE / "HealthDataSharing.sol")], solc_version="0.8.20",
                                  output_values=["abi", "bin"])
        iface = next(iter(out.values()))
        self.w3 = Web3(EthereumTesterProvider())
        a = self.w3.eth.accounts
        self.admin, self.patient, self.hospital, self.researcher, self.outsider = a[:5]
        C = self.w3.eth.contract(abi=iface["abi"], bytecode=iface["bin"])
        tx = C.constructor().transact({"from": self.admin})
        rc = self.w3.eth.wait_for_transaction_receipt(tx)
        self.c = self.w3.eth.contract(address=rc.contractAddress, abi=iface["abi"])
        self.store = OffChainStore()
    def _tx(self, fn, who):
        return self.w3.eth.wait_for_transaction_receipt(fn.transact({"from": who}))
    def set_role(self, acct, role): return self._tx(self.c.functions.setRole(acct, self.ROLE[role]), self.admin)
    def register_record(self, record, hospital=None):
        h = self.store.put(record)
        rc = self._tx(self.c.functions.registerRecord(self.patient, h), hospital or self.hospital)
        return self.c.functions.recordCount().call(), h
    def set_consent(self, rid, researcher, allowed, who=None):
        return self._tx(self.c.functions.setConsent(rid, researcher, allowed), who or self.patient)
    def request(self, rid, who):
        """On-chain access request (always logged). Returns granted bool from the event."""
        rc = self._tx(self.c.functions.requestAccess(rid), who)
        ev = self.c.events.AccessLogged().process_receipt(rc)[0]["args"]
        return ev["granted"]
    def retrieve(self, rid, who, config=None, **kw):
        """Authorized retrieval: off-chain store releases plaintext only if the chain granted access."""
        if not self.request(rid, who):
            return None
        data_hash = self.c.functions.records(rid).call()[2]
        rec = self.store.decrypt(data_hash)
        if config:
            rec = config([rec], **kw)
            rec = rec[0] if rec else None
        return rec
    def anchor_update(self, blob_hash, who):
        return self._tx(self.c.functions.anchorUpdate(blob_hash), who)
    def audit_log(self):
        evs = self.c.events.AccessLogged().get_logs(from_block=0)
        return [(e["args"]["auditId"], e["args"]["recordId"], e["args"]["requester"], e["args"]["granted"]) for e in evs]
