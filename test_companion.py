"""Replay the saved grader verdicts without a model or a network connection."""
import csv
import hashlib
import json
import math
import unittest
from collections import Counter
from pathlib import Path

import grader
import run_all

HERE = Path(__file__).resolve().parent


class TestCompanion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.saved = json.loads((HERE / "results/gradings.json").read_text())
        cls.items = grader.load_items()
        cls.prompts = {p["id"]: p for p in cls.saved["prompts"]}

    def test_inputs(self):
        hashes = self.saved["meta"]["data"]
        for name, key in (("answers.csv", "answers_csv_sha256"), ("examples.json", "examples_json_sha256")):
            self.assertEqual(hashlib.sha256((HERE / "data" / name).read_bytes()).hexdigest(), hashes[key])
        self.assertEqual(len(self.items), 100)
        self.assertEqual(len({it["question_id"] for it in self.items}), 50)
        self.assertEqual(sum(it["human_correct"] for it in self.items), 50)
        designs = run_all.build_prompts(grader.load_examples())
        self.assertEqual(set(self.prompts), {p["id"] for p in designs})
        for p in designs:
            observed = self.prompts[p["id"]]
            self.assertEqual(observed["example_ids"], [e["id"] for e in p["examples"]])
            self.assertEqual(observed["example_labels"], run_all.labels_string(p["examples"]))

    def test_scores_against_human_labels(self):
        with (HERE / "exports/scores_by_prompt.csv").open() as f:
            scores = {row["prompt_id"]: row for row in csv.DictReader(f)}
        self.assertEqual(set(scores), set(self.prompts))
        for pid, p in self.prompts.items():
            human = [it["human_correct"] for it in self.items]
            verdicts = p["verdict_correct"]
            self.assertEqual(len(verdicts), len(human))
            counts = Counter(zip(verdicts, human))
            for key, value in {"agree_pct": counts[True, True] + counts[False, False],
                               "accept_pct": counts[True, True] + counts[True, False],
                               "false_accepts_of_50": counts[True, False],
                               "false_rejects_of_50": counts[False, True]}.items():
                self.assertEqual(p["score"][key], value, (pid, key))
                self.assertEqual(float(scores[pid][key]), value, (pid, key))

    def test_item_export(self):
        indexes = {it["candidate_id"]: i for i, it in enumerate(self.items)}
        seen = set()
        with (HERE / "exports/item_p_correct.csv").open() as f:
            for row in csv.DictReader(f):
                pid, cid = row["prompt_id"], row["candidate_id"]
                self.assertNotIn((pid, cid), seen)
                seen.add((pid, cid))
                p, i = self.prompts[pid], indexes[cid]
                m = p["margin_logits"][i]
                self.assertEqual(float(row["margin_logits"]), m)
                self.assertAlmostEqual(float(row["p_correct"]), 1 / (1 + math.exp(-m)), places=4)
                self.assertEqual(row["verdict"], "correct" if p["verdict_correct"][i] else "incorrect")
        self.assertEqual(len(seen), len(self.prompts) * len(self.items))


if __name__ == "__main__":
    unittest.main(verbosity=2)
