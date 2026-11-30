"""Fast unit tests (CPU only, no LLM). Run: python -m unittest tests.test_core"""
from __future__ import annotations

import json
import math
import unittest
from pathlib import Path

import numpy as np

from bt4rec.behavior.windows import chunk_windows
from bt4rec.eval.metrics import metrics_from_ranks, paired_bootstrap
from bt4rec.ranking.parse import sanitize_ranking


class WindowTest(unittest.TestCase):
    def test_last_window_overlaps(self):
        valid = [(i, {"item_id": str(i)}) for i in range(8)]
        wins = chunk_windows("u", valid, 3)
        self.assertEqual([w.positions for w in wins], [[0, 1, 2], [3, 4, 5], [5, 6, 7]])


class RankingAndMetricsTest(unittest.TestCase):
    def test_sanitize_repairs(self):
        ids = [f"i{k}" for k in range(5)]
        ranking, complete, n, ok, reason, _ = sanitize_ranking(
            json.dumps({"ranking": ["C03", "C03", "C01"]}), ids)
        self.assertEqual(ranking, ["i2", "i0", "i1", "i3", "i4"])
        self.assertFalse(complete)
        self.assertTrue(ok)
        self.assertIn("duplicate", reason)
        ranking, *_ = sanitize_ranking("garbage", ids)
        self.assertEqual(ranking, ids)

    def test_metrics(self):
        m = metrics_from_ranks([1, 2, 11])
        self.assertAlmostEqual(m["Hit@1"], 1 / 3)
        self.assertAlmostEqual(m["NDCG@10"], (1 + 1 / math.log2(3)) / 3)
        self.assertAlmostEqual(m["MRR"], (1 + 0.5 + 1 / 11) / 3)

    def test_paired_bootstrap_direction(self):
        rows = [{"rankings": {"a": {"target_rank": 1}, "b": {"target_rank": 10}}} for _ in range(30)]
        res = paired_bootstrap(rows, "a", "b", n_boot=200)
        self.assertGreater(res["MRR"]["mean_diff"], 0)
        self.assertLess(res["MRR"]["p_two_sided"], 0.05)


class ConfigTest(unittest.TestCase):
    def test_dataset_configs_parse(self):
        import yaml
        root = Path(__file__).resolve().parents[1] / "configs" / "datasets"
        for p in root.glob("*.yaml"):
            cfg = yaml.safe_load(p.read_text())
            for key in ("dataset", "history_size", "window_size", "eval_users", "candidate_file", "how_v2_dir"):
                self.assertIn(key, cfg, p.name)


class PromptTest(unittest.TestCase):
    def test_native_and_tree_prompts(self):
        from bt4rec.ranking.prompts import build_rank_prompt, ordered_shortlist_prompt
        c = [{"item_id": f"i{k}", "title": f"T{k}", "category": "Pop"} for k in range(4)]
        latest = {"recommendation_behavior": "Prefers jazz albums", "semantic_focus": ["jazz"]}
        how = {"latest_choices": ['#2 "T1": continues the genre thread of #1 "T0" (latest)']}
        native = build_rank_prompt(history_items=c[:2], candidate_items=c, latest_behavior=None,
                                   predicted_transition=None)
        self.assertNotIn("Prefers jazz albums", native)
        self.assertIn("Candidate input order is RANDOM", native)
        for template in ("hist", "paper"):
            p = ordered_shortlist_prompt(c[:2], c[:3], latest, how, template)
            self.assertIn("Prefers jazz albums", p)
            self.assertIn("LISTED BEST FIRST", p)
            self.assertIn("continues the genre thread", p)
            self.assertNotIn("Candidate input order is RANDOM", p)
            self.assertEqual(p.count("OUTPUT REQUIREMENTS"), 1)
            self.assertIn("[C03]", p)
            self.assertNotIn("[C04]", p)
        self.assertIn("PRIMARY evidence", ordered_shortlist_prompt(c[:2], c[:3], latest, how, "hist"))


class CostTest(unittest.TestCase):
    def test_per_user_and_shared(self):
        from bt4rec.eval.cost import CostTracker
        t = CostTracker("x")
        t.llm("profile", "u1", 100, 10)
        t.llm("profile", "u2", 50, 5)
        t.llm("knowledge", None, 30, 3)
        t.llm("merge", None, 7, 1, phase="offline")
        s = t.summary(["u1", "u2"])
        self.assertEqual(s["online"]["llm_calls_total"], 3)
        self.assertAlmostEqual(s["online"]["llm_calls_per_user"], 1.5)
        self.assertAlmostEqual(s["online"]["input_tokens_per_user"], 90.0)
        self.assertEqual(s["online"]["shared_calls"]["calls"], 1)
        self.assertEqual(s["online"]["attributable_calls_per_user"]["mean"], 1.0)
        self.assertAlmostEqual(s["end_to_end_per_eval_user"]["llm_calls"], 2.0)


class HowV2Test(unittest.TestCase):
    """HOW v2 extraction parsing, tree scoring and the ranking loop (no LLM)."""

    def test_record_fields_merge_code_facts(self):
        from bt4rec.behavior import how_v2 as H
        from bt4rec.behavior.windows import Window
        items = {"a": {"title": "Halo 3 - Xbox 360", "categories": [["Video Games", "Xbox 360"]]},
                 "b": {"title": "Halo 4 - Xbox 360", "categories": [["Video Games", "Xbox 360"]]},
                 "c": {"title": "Mario Kart 8 - Wii U", "categories": [["Video Games", "Wii U"]]}}
        info = lambda i: {"item_id": i, "item_name": items[i]["title"], "item_category": "Video Games",  # noqa: E731
                          "action_type": "purchase"}
        H.configure(items, "Video_Games", {"u": [(0, info("a"))]})
        w = Window("u", [info("b"), info("c")], [1, 2])
        prompt, facts, n_prior = H.build_prompt(w)
        self.assertEqual(n_prior, 1)
        self.assertIn("Earlier history (reference only", prompt)
        self.assertIn("series", facts[2]["continues"])            # Halo 4 continues the Halo series of #1
        resp = json.dumps({"recommendation_behavior": "Xbox shooters", "semantic_focus": ["halo"],
                           "steps": [{"item": 3, "opens": [{"aspect": "platform", "relation": "adjacent"}]}],
                           "confidence": 0.8})
        f = H.record_fields(w, resp, facts, n_prior)
        self.assertTrue(f["parse_ok"])
        self.assertEqual([s["item_id"] for s in f["how_steps"]], ["b", "c"])
        self.assertEqual(f["how_steps"][0]["continues"][0]["ref_ids"], ["a"])
        self.assertIn(("platform", "adjacent"), [(e["aspect"], e["relation"]) for e in f["how_steps"][1]["opens"]])
        shown = H.render_personal(H.steps_of(f), ["a", "b", "c"], ["Halo 3", "Halo 4", "Mario Kart 8"])
        self.assertTrue(any('#1 "Halo 3"' in line for line in shown["latest_choices"]))
        self.assertEqual(H.steps_of({"thread_steps": [1]}), [1])  # caches built before the rename

    def test_state_tree_backoff(self):
        from bt4rec.tree.comemtree import StateTree
        t = StateTree(3, 2)
        for _ in range(10):
            t.add([0], 1)
        t.add([2], 0)
        p, d = t.dist([0], 1, beta=2, min_support=5)
        self.assertEqual(d, 1)
        self.assertEqual(int(np.argmax(p)), 1)
        p, d = t.dist([2], 1, beta=2, min_support=5)   # too little support -> root
        self.assertEqual(d, 0)

    def test_end_to_end_scores_and_ranking(self):
        import os
        import tempfile

        from bt4rec.behavior import how_v2 as H
        from bt4rec.behavior.windows import make_train_windows
        from bt4rec.cli import run, score_tree
        from bt4rec.ranking.parse import sanitize_ranking
        from tests.fixtures.synthetic import FakeRanker, write_dataset

        def parse(_, raw, ids):
            ranking, complete, n, ok, reason, order = sanitize_ranking(raw, ids)
            return ranking, {"parse_ok": ok, "parse_complete": complete, "parsed_candidate_order_1based": order}

        old = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            try:
                ds = write_dataset(Path(tmp), n_users=40)
                items = json.loads((ds / "items.json").read_text())
                seqs = json.loads((ds / "user_sequences.json").read_text())
                negs = json.loads((ds / "user_negatives.json").read_text())
                users = sorted(seqs)
                (ds / "protocol").mkdir()
                (ds / "protocol" / "eval_users_1000.json").write_text(json.dumps(users))
                cands = {u: {"candidates": sorted(negs[u]["test_neg"][:19] + seqs[u]["test"]),
                             "target": seqs[u]["test"]} for u in users}
                (ds / "protocol" / "user_candidates_testpool1000_seed42.json").write_text(json.dumps(cands))
                H.configure(items, "CDs", {})
                pre = Path("precomputed/CDs_how_v2")
                pre.mkdir(parents=True)
                train_rows, test_rows = [], []
                for u in users:
                    tr = seqs[u]["train"]
                    beh = []
                    for j, w in enumerate(make_train_windows(u, tr, items, 20, 3)):
                        steps = []
                        for it, p in zip(w.items, w.positions):
                            st = H.item_steps(tr[max(0, p - 20):p], it["item_id"], "music")
                            steps.append({"item_id": it["item_id"],
                                          "continues": [{"aspect": a, "ref_ids": [], "gap": st["n"] - max(r)}
                                                        for a, r in st["continues"].items()],
                                          "opens": [{"aspect": a, "relation": "new"} for a, _ in st["opens"]]})
                        rec = {"recommendation_behavior": "jazz", "semantic_focus": ["jazz"], "window_index": j,
                               "how_steps": steps}
                        train_rows.append({**rec, "user_id": u, "interaction_sequence": w.items})
                        beh.append(rec)
                    test_rows.append({"user_id": u, "precompute_ok": True, "generated_behaviors": beh})
                (pre / "train_shared.jsonl").write_text("\n".join(json.dumps(r) for r in train_rows))
                (pre / "test_shared.jsonl").write_text("\n".join(json.dumps(r) for r in test_rows))

                score_tree.main(["--dataset", "CDs", "--ks", "2,3", "--max-order", "2"])
                scores = json.loads(Path("results/tree_scores_CDs.json").read_text())
                self.assertEqual(set(scores["users"]), set(users))
                self.assertEqual(len(scores["users"][users[0]]["tree"]), 20)

                run.RANKER_FACTORY = lambda a: FakeRanker(parse_fn=parse)
                run.main(["--dataset", "CDs", "--modes", "native,tree", "--run-dir", "r", "--max-users", "10"])
                rows = [json.loads(x) for x in Path("r/rankings.jsonl").read_text().splitlines()]
                self.assertEqual(len(rows), 10)
                for r in rows:
                    self.assertEqual(len(r["rankings"]["tree"]["ranked_item_ids"]), 20)
                    self.assertEqual(len(r["rankings"]["native"]["ranked_item_ids"]), 20)
                    self.assertEqual(len(r["tree_shortlist"]), 10)
                prompt = Path("r/prompt_example.txt").read_text()
                self.assertIn("LISTED BEST FIRST", prompt)
                summary = json.loads(Path("r/summary.json").read_text())
                self.assertTrue(summary["metrics"]["tree"] and summary["paired_bootstrap_tree_vs_native"])
            finally:
                run.RANKER_FACTORY = None
                os.chdir(old)


if __name__ == "__main__":
    unittest.main()
