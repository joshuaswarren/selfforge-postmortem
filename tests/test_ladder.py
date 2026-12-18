"""The context-size ladder: windows, retrieval order, the spend guard and scoring."""
import json
import pathlib
import subprocess
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import pack_ladder  # noqa: E402
import pack_synthesis as ps  # noqa: E402
import score_ladder  # noqa: E402


class Windows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec = pack_ladder.build()
        cls.data = ps.load()

    def test_the_committed_spec_is_what_the_packer_builds(self):
        committed = json.loads((ROOT / "packed" / "prompts_ladder.json").read_text())
        self.assertEqual(committed, self.spec)

    def test_every_arm_holds_its_share_of_the_bytes_and_only_real_runs(self):
        every = {r["_key"] for g in ps.GENS for r in self.data[g]}
        total = self.spec["full_rendered_bytes"]
        for name, arm in self.spec["arms"].items():
            self.assertTrue(set(arm["keys"]) <= every, name)
            self.assertEqual(len(arm["keys"]), len(set(arm["keys"])), name)
            self.assertEqual(arm["n_runs"], len(arm["keys"]), name)
            share = arm["rendered_bytes"] / total
            self.assertGreaterEqual(share, arm["fraction"], name)
            self.assertLess(share, arm["fraction"] + 0.01, name)

    def test_the_two_policies_choose_different_runs_and_random_ignores_the_question(self):
        arms = self.spec["arms"]
        self.assertNotEqual(arms["ladder_random_p25"]["keys"], arms["ladder_bm25_p25"]["keys"])
        self.assertEqual(pack_ladder.build()["arms"]["ladder_random_p25"]["keys"], arms["ladder_random_p25"]["keys"])

    def test_a_window_renders_only_its_runs_and_says_how_many(self):
        arm = self.spec["arms"]["ladder_bm25_p125"]
        text = pack_ladder.context_for(arm, self.data)
        self.assertIn(f"WINDOW - {arm['n_runs']} OF THE 960 MEASURED RUNS", text)
        self.assertEqual(text.count("--- run "), arm["n_runs"])
        outside = next(k for k in (r["_key"] for r in self.data["g34"]) if k not in set(arm["keys"]))
        self.assertNotIn(f"--- run {outside} ", text)

    def test_the_full_pack_is_unchanged_by_window_support(self):
        full = ps.build_lineage_pack(self.data)
        self.assertEqual(full, (ROOT / "packed" / "prompt_lineage.md").read_text())

    def test_the_full_pack_keeps_an_empty_generation_heading_and_a_window_drops_it(self):
        gap = {g: [r for r in rows if not (g == "g33" and r["task_id"] == "opt-001")] for g, rows in self.data.items()}
        block = ps.build_lineage_pack(gap).split("--- TASK opt-001", 1)[1].split("--- TASK", 1)[0]
        self.assertIn("[g33]", block)
        keep = {r["_key"] for g in ps.GENS for r in gap[g] if r["task_id"] == "opt-001"}
        window = ps.build_lineage_pack(gap, keep=keep).split("--- TASK opt-001", 1)[1].split("--- TASK", 1)[0]
        self.assertNotIn("[g33]", window)

    def test_the_question_says_the_window_is_partial_and_keeps_the_output_format(self):
        q = self.spec["arms"]["ladder_random_p25"]["question"]
        self.assertIn("a WINDOW of 243 of the 960", q)
        self.assertNotIn("COMPLETE", q)
        self.assertIn("CYCLE <type> <subject> :: <one-line evidence", q)
        self.assertIn("TOTAL_CYCLES: <n>", q)


class Retrieval(unittest.TestCase):
    def test_bm25_ranks_the_runs_that_match_the_query_first(self):
        docs = {"a-1": "matrix multiply shape mismatch error", "a-2": "ran clean fast", "a-3": "shape shape mismatch"}
        order = pack_ladder.bm25_ranking(docs, "shape mismatch")
        self.assertEqual(order[:2], ["a-3", "a-1"])
        self.assertEqual(order[2], "a-2")

    def test_ties_break_on_the_key(self):
        docs = {"b": "same words", "a": "same words"}
        self.assertEqual(pack_ladder.bm25_ranking(docs, "words"), ["a", "b"])

    def test_the_budget_takes_whole_runs_and_at_least_one(self):
        sizes = {"a": 40, "b": 40, "c": 40}
        self.assertEqual(pack_ladder.take_to_budget(["a", "b", "c"], sizes, 50), ["a", "b"])
        self.assertEqual(pack_ladder.take_to_budget(["a", "b", "c"], sizes, 0), ["a"])
        self.assertEqual(pack_ladder.take_to_budget(["a", "b", "c"], sizes, 80), ["a", "b"], "exact fit stops")


class Spend(unittest.TestCase):
    def run_script(self, *args):
        return subprocess.run([sys.executable, str(ROOT / "scripts" / "run_ladder.py"), *args],
                              capture_output=True, text=True, check=False)

    def test_a_live_run_without_the_flag_is_refused_before_any_key_is_read(self):
        result = self.run_script()
        self.assertEqual(result.returncode, 1)
        self.assertIn("refusing to spend: pass --confirm-spend", result.stderr)

    def test_a_dry_run_prints_the_worst_case_and_makes_no_call(self):
        result = self.run_script("--dry-run")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("worst case at list price: $0.42 for 12 calls", result.stdout)


class Scoring(unittest.TestCase):
    def test_a_stored_response_scores_the_same_as_the_head_to_head(self):
        truth = json.loads((ROOT / "results" / "cycles.json").read_text())["cycles"]
        stored = json.loads((ROOT / "results" / "synthesis_full_detect.json").read_text())
        head_to_head = json.loads((ROOT / "results" / "synthesis.json").read_text())["detection"]["full_detect"]
        got = score_ladder.row("full_detect", "full", 1.0, 960, stored["response"], stored["usage"], truth)
        self.assertEqual(got["f1"], head_to_head["overall"]["f1"])
        self.assertEqual((got["tp"], got["fp"], got["fn"]), (29, 0, 1))
        self.assertEqual(got["input_tokens"], 122454)

    def test_an_empty_response_reports_nothing_and_scores_zero(self):
        truth = json.loads((ROOT / "results" / "cycles.json").read_text())["cycles"]
        got = score_ladder.row("x", "random", 0.25, 243, "", {"input_tokens": 5}, truth)
        self.assertEqual((got["reported"], got["tp"], got["f1"]), (0, 0, 0.0))
        self.assertEqual(got["fn"], len(truth))


if __name__ == "__main__":
    unittest.main()
