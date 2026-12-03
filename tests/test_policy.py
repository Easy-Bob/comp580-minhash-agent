import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import policy as P  # noqa: E402

BODY = ("Hi, I'm using SyncVault 4.2.7 on Windows 11. Whenever I open the app since the weekend "
        "it shows 'E-1211: local database is locked'. The scheduled backup overlaps with my "
        "morning login time. Waiting ten minutes and opening it again makes it work. "
        "What I tried so far: restarting the machine. No luck. Thanks, Grace")


def env_with(history, extra=None):
    env = tempfile.mkdtemp()
    with open(os.path.join(env, "history.jsonl"), "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in history)
    for name, obj in (extra or {}).items():
        with open(os.path.join(env, name), "w") as f:
            json.dump(obj, f)
    return env


def ticket(**kw):
    rec = {"hid": "H-1", "product": "SyncVault", "error_code": "E-1211", "platform": "windows",
           "resolution_id": "R-01", "subject": "E-1211: database locked", "body": BODY}
    rec.update(kw)
    return rec


class TestNormalisers(unittest.TestCase):
    def test_ids_and_frames(self):
        self.assertEqual(P.norm_id("E-1042"), P.norm_id("e1042"))
        self.assertEqual(P.norm_id("R-07"), P.norm_id("R-7"))
        self.assertEqual(P.norm_frame("lattice/net/http.py::fetch"), P.norm_frame("lattice.net.http.fetch"))

    def test_authors_and_doi(self):
        same = {P.norm_author(a) for a in ["Priya Nair", "Nair, Priya", "P. Nair", "Nair,P."]}
        self.assertEqual(same, {("nair", "p")})
        self.assertEqual(P.norm_doi("https://doi.org/10.5555/ICML.1"), P.norm_doi("doi: 10.5555/icml.1"))

    def test_docs_status_class(self):
        key = P._docs_key({"title": "CHG-4412: Payroll", "body": "The change is authorised."})
        self.assertEqual(key, ("CHG-4412", "approved"))
        self.assertIsNone(P._docs_key({"title": "CHG-4412", "body": "approved, then declined"}))


class TestTickets(unittest.TestCase):
    def setUp(self):
        self.policy = P.TaskReuse("tickets", env_with([ticket()]))

    def test_duplicate_is_reused(self):
        task = ticket(tid="T-1", error_code="e1211", body=BODY + " Regards.")
        hit = self.policy.lookup(task)
        self.assertEqual(hit["answer"], {"resolution_id": "R-01"})
        self.assertEqual(hit["match"], "H-1")

    def test_hard_negative_same_text_other_code(self):
        self.assertIsNone(self.policy.lookup(ticket(tid="T-2", error_code="E-1212")))
        self.assertEqual(self.policy.last["reason"], "key_mismatch")

    def test_hard_negative_same_text_other_platform(self):
        self.assertIsNone(self.policy.lookup(ticket(tid="T-3", platform="macos")))

    def test_unrelated_text_same_key_is_not_reused(self):
        task = ticket(tid="T-4", body="Sync stopped after I moved my vault to an external drive.")
        self.assertIsNone(self.policy.lookup(task))

    def test_verified_answer_is_indexed_and_conflicts_abstain(self):
        twin = ticket(tid="T-5", body=BODY + " It also fails on the office network.")
        self.policy.add(twin, {"resolution_id": "R-09"})  # same key, near-identical, other answer
        self.assertIsNone(self.policy.lookup(ticket(tid="T-6")))
        self.assertEqual(self.policy.last["reason"], "conflict")

    def test_invalid_answer_never_indexed(self):
        self.policy.add(ticket(tid="T-7", product="MeshMail"), {"wrong": "shape"})
        self.assertNotIn("T-7", self.policy.entries)


class TestCalibration(unittest.TestCase):
    def test_history_hard_negative_raises_threshold(self):
        twin = ticket(hid="H-2", resolution_id="R-02",
                      body=BODY.replace("The scheduled backup overlaps with my morning login time.",
                                        "Our antivirus scans the data folder every hour."))
        policy = P.TaskReuse("tickets", env_with([ticket(), twin]))
        self.assertGreater(policy.calibration["worst_negative"], 0.0)
        self.assertGreaterEqual(policy.threshold, policy.calibration["worst_negative"] + P.MARGIN - 1e-9)


class TestDocsAndCorpus(unittest.TestCase):
    def test_docs_answer_points_at_history_record(self):
        rec = {"hid": "H-abc123", "category": "change-approved", "title": "CHG-4412: Payroll Gateway",
               "body": "Summary. The Payroll Gateway change is approved by the board as of today."}
        policy = P.TaskReuse("docs", env_with([rec]))
        hit = policy.lookup({"tid": "T-1", "title": "chg-4412: Payroll Gateway", "body": rec["body"]})
        self.assertEqual(hit["answer"], {"category": "change-approved", "duplicate_of": "H-abc123"})
        flipped = {"tid": "T-2", "title": rec["title"], "body": rec["body"].replace("approved", "declined")}
        self.assertIsNone(policy.lookup(flipped))

    def test_corpus_other_scenario_is_not_reused(self):
        rec = {"hid": "H-1", "scenario": "FLT-1836", "kind": "missing_mount", "target": None,
               "subject": "FLT-1836: which host is missing a mount",
               "body": "Every proxy host should have the same mounts. Which host is missing one?",
               "answer": {"host": "proxy-05", "mount": "/srv/cache"}}
        policy = P.TaskReuse("hosts", env_with([rec]))
        self.assertIsNotNone(policy.lookup(dict(rec, tid="T-1", scenario="flt1836")))
        self.assertIsNone(policy.lookup(dict(rec, tid="T-2", scenario="FLT-1837")))


if __name__ == "__main__":
    unittest.main()
