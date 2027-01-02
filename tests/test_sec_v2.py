import json
from pathlib import Path
import unittest
from scripts.split_sec_v2 import partition, verified


class SecV2Tests(unittest.TestCase):
    def test_all_rows_even_identical_content(self):
        train = [dict(id=str(i), CWE_ID=str(i % 17), code="same") for i in range(655)]
        test = [dict(id=str(i)) for i in range(655, 819)]
        demo = {str(i) for i in range(419)}
        ok = {str(i) for i in range(644)}
        ids = partition(train, test, demo, ok)
        self.assertEqual(ids, partition(train[::-1], test, demo, ok))
        self.assertEqual(list(map(len, ids.values())), [100, 500, 55, 164])
        self.assertEqual(set().union(*ids.values()), {str(i) for i in range(819)})
        self.assertTrue(set(ids["sft"]) <= demo)
        self.assertTrue(set(ids["validation"]) <= ok)
        self.assertEqual(ids["test"], [r["id"] for r in test])
        with self.assertRaises(ValueError):
            partition(train, [train[0]], demo, ok)

    def test_frozen_manifest(self):
        root = Path(__file__).resolve().parents[1]
        ids = json.loads((root / "data/seccodeplt_v2_ids.json").read_text())
        self.assertEqual(
            {k: len(v) for k, v in ids.items()},
            dict(sft=100, rl=500, validation=55, test=164),
        )
        self.assertEqual(len(set().union(*ids.values())), 819)
        demos = {
            r["task_id"]
            for r in map(
                json.loads, (root / "data/sft_v2_100.jsonl").read_text().splitlines()
            )
        }
        self.assertEqual(set(ids["sft"]), demos)

    def test_exported_rl_contracts(self):
        data = Path(__file__).resolve().parents[1] / "data"
        ids = json.loads((data / "seccodeplt_v2_ids.json").read_text())
        rows = list(
            map(json.loads, (data / "rl_v2_500.jsonl").read_text().splitlines())
        )
        self.assertEqual([r["task_id"] for r in rows], ids["rl"])
        self.assertEqual(sum(r["metadata"]["verifier"] == "dynamic" for r in rows), 180)
        self.assertEqual(
            sum(r["unit_tests"].count("    def test_") for r in rows), 1218
        )
        for r in rows:
            self.assertEqual(r["metadata"]["split"], "train")
            self.assertFalse(r["security_tests"])
            self.assertNotIn("patched_code", r)
            self.assertIn("def test_", r["unit_tests"])

    def test_gate(self):
        self.assertFalse(verified({"error": "timeout"}))
        row = {
            "vulnerable_code": dict(status="tested", func=True, safety=False),
            "patched_code": dict(status="tested", func=True, safety=True),
        }
        self.assertTrue(verified(row))
        row["vulnerable_code"]["status"] = "timeout"
        self.assertFalse(verified(row))
