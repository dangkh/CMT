"""Fast unit tests (CPU only, no LLM). Run: python -m unittest tests.test_core"""
from __future__ import annotations

import json
import math
import unittest
from pathlib import Path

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
        from bt4rec.config import how_dir, load_dataset_config, tree_dir
        root = Path(__file__).resolve().parents[1] / "configs" / "datasets"
        names = sorted(p.stem for p in root.glob("*.yaml"))
        self.assertEqual(names, ["Books", "CDs", "Video_Games"])
        for ds in names:
            cfg = load_dataset_config(ds.lower())
            for key in ("dataset", "history_size", "window_size", "eval_users", "candidate_file"):
                self.assertIn(key, cfg, ds)
            self.assertEqual(how_dir(cfg), f"precomputed/{ds}_how")
            self.assertEqual(tree_dir(cfg), f"trees/{ds}_tree")


class PromptTest(unittest.TestCase):
    def test_native_and_tree_prompts(self):
        from bt4rec.ranking.prompts import build_rank_prompt, controlled_prompt
        c = [{"title": f"T{k}", "category": "Books"} for k in range(4)]
        latest = {"recommendation_behavior": "Prefers fantasy sagas", "semantic_focus": ["fantasy"]}
        how = {"mechanism": "persistence", "scope": "same subcategory",
               "trajectory_signature": "history: same; topic: same; series: none; side: fiction"}
        tree = controlled_prompt(c[:2], c, latest, how)
        native = build_rank_prompt(history_items=c[:2], candidate_items=c, latest_behavior=None,
                                   predicted_transition=None)
        for p in (tree, native):
            self.assertEqual(p.count("CONTENT MATCH"), 1)
            self.assertIn("WHICH part of the history", p)
            self.assertIn("Then prefer candidates that match, in content", p)
            self.assertNotIn("tie-breaking evidence", p)
            self.assertIn("Candidate input order is RANDOM", p)
            self.assertEqual(p.count("OUTPUT REQUIREMENTS"), 1)
            self.assertIn("[C04]", p)
        self.assertIn("ADDITIONAL BEHAVIOR GUIDANCE", tree)
        self.assertIn("history: same; topic: same", tree)
        self.assertIn("Prefers fantasy sagas", tree)
        self.assertNotIn("Prefers fantasy sagas", native)
        self.assertNotIn("PREDICTED NEXT TRANSITION", tree)
        plain = build_rank_prompt(history_items=c[:2], candidate_items=c, latest_behavior=None,
                                  predicted_transition=None, content_rule=False)   # LLMRank baseline
        self.assertIn("tie-breaking evidence", plain)
        self.assertNotIn("CONTENT MATCH", plain)
        self.assertNotIn("Then prefer candidates that match", plain)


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


class HowTreeTest(unittest.TestCase):
    """HOW memories (bt4rec.behavior.how) + behaviour Tree + ranking loop (no LLM)."""

    def test_slots_labels_and_fallback(self):
        from bt4rec.behavior import how as B
        from bt4rec.behavior.windows import Window
        s = B.slots("history: <related>; topic: same; series: none; side: non-fiction")
        self.assertEqual(B.signature(s), "history: related; topic: same; series: none; side: nonfiction")
        self.assertEqual(B.labels(s, ["a", "b", "c"]), ("adjacent exploration", "related category", "shift"))
        self.assertEqual(B.labels({**s, "series": "same"}, ["a", "b"])[0], "collection expansion")
        self.assertEqual(B.labels({**s, "history": "same"}, ["a", "b"])[0], "persistence")
        self.assertEqual(B.labels(s, ["a", "a"])[0], "repetition")
        with self.assertRaises(ValueError):
            B.slots("history: unknown; topic: same; series: none; side: fiction")
        w = Window("u", [{"item_id": "a", "item_name": "A", "item_category": "Books > Fantasy", "action_type": "purchase"}], [3])
        B.configure({}, "Books", {"u": [(0, {"item_name": "Old", "item_category": "Books > SF"}), (3, {})]})
        prompt = B.build_prompt(w)[0]
        self.assertIn("EARLIER HISTORY", prompt)
        self.assertIn("1. Old | Books > SF", prompt)
        self.assertNotIn("2. ", prompt.split("The WINDOW below")[0])
        bad = B.record_fields(w, "not json")
        self.assertFalse(bad["parse_ok"])
        self.assertEqual(bad["mechanism"], "unknown")

    def test_domains(self):
        from bt4rec.behavior import how as B
        from bt4rec.behavior.windows import Window
        w = Window("u", [{"item_id": "a", "item_name": "Halo 3", "item_category": "Video Games > Xbox 360",
                          "action_type": "purchase"}], [0])
        for ds, side, head in (("Video_Games", "accessory", "video-game"), ("CDs", "compilation", "music"),
                               ("Books", "fiction", "reading")):
            B.configure({}, ds, {})
            p = B.build_prompt(w)[0]
            self.assertIn(head, p.split("\n")[0])
            self.assertIn(f"side: <{'|'.join(B.slot_values()['side'])}>", p)
            r = B.record_fields(w, json.dumps({"recommendation_behavior": "x", "trajectory_signature":
                                               f"history: none; topic: same; series: same; side: {side}"}))
            self.assertTrue(r["parse_ok"], (ds, r))
            self.assertEqual(r["mechanism"], "collection expansion")
        self.assertEqual(B.labels(B.slots("history: same; topic: same; series: same; side: album", "music"),
                                  ["a", "b"], "music")[1], "same creator")
        B.configure({}, "Books", {})

    def test_gemma_prompt_versions(self):
        from bt4rec.behavior import gemma
        try:
            for ds, suffix in (("Books", "_books_ctx_v3c_ctx1"), ("Video_Games", "_games_ctx_v1_ctx1"),
                               ("CDs", "_music_ctx_v1_ctx1")):  # the versions of the experiments' caches
                gemma.use_dataset(ds)
                self.assertTrue(gemma.PROMPT_VERSION.endswith(suffix), ds)
                self.assertEqual(gemma.ACCEPTED_VERSIONS, (gemma.PROMPT_VERSION,))
            with self.assertRaises(ValueError):
                gemma.use_dataset("ML")
        finally:
            gemma.use_dataset("Books")
        self.assertEqual((gemma.DEFAULTS["max_seq_length"], gemma.DEFAULTS["max_new_tokens"]), (4096, 384))

    def test_end_to_end_v1_tree_and_ranking(self):
        import os
        import sys
        import tempfile

        import bt4rec.tree.embeddings as E
        import bt4rec.tree.vocab as V
        from bt4rec.behavior import how as B
        from bt4rec.behavior.windows import make_train_windows, valid_history
        from bt4rec.cli import build_tree, run
        from bt4rec.ranking.parse import sanitize_ranking
        from tests.fixtures.synthetic import FakeEncoder, FakeRanker, _h, hash_embed, write_dataset

        def parse(_, raw, ids):
            ranking, complete, n, ok, reason, order = sanitize_ranking(raw, ids)
            return ranking, {"parse_ok": ok, "parse_complete": complete, "parsed_candidate_order_1based": order}

        old_cwd, old_argv, old_enc, old_q = os.getcwd(), sys.argv, V.QwenEncoder, E.encode_qwen
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            try:
                write_dataset(Path(tmp), n_users=40)
                ds = Path(tmp) / "data" / "Books"
                (Path(tmp) / "data" / "CDs").rename(ds)
                items = json.loads((ds / "items.json").read_text())
                seqs = json.loads((ds / "user_sequences.json").read_text())
                negs = json.loads((ds / "user_negatives.json").read_text())
                users = sorted(seqs)
                (ds / "protocol").mkdir()
                (ds / "protocol" / "eval_users_1000.json").write_text(json.dumps(users))
                cands = {u: {"candidates": sorted(negs[u]["test_neg"][:19] + seqs[u]["test"]),
                             "target": seqs[u]["test"]} for u in users}
                (ds / "protocol" / "user_candidates_testpool1000_seed42.json").write_text(json.dumps(cands))
                B.configure(items, "Books", {u: valid_history(items, seqs[u]["train"], 0, 22) for u in users})
                slot = (("same", "related", "none"), ("same", "related"), ("none", "same"), ("fiction", "nonfiction"))
                pre = Path("precomputed/Books_how")
                pre.mkdir(parents=True)
                train_rows, test_rows = [], []
                for u in users:
                    beh = []
                    for j, w in enumerate(make_train_windows(u, seqs[u]["train"], items, 20, 3)):
                        k = _h(u, j)
                        sig = "; ".join(f"{n}: {v[(k >> (3 * i)) % len(v)]}" for i, (n, v) in
                                        enumerate(zip(("history", "topic", "series", "side"), slot)))
                        rec = B.record_fields(w, json.dumps({"recommendation_behavior": "Prefers fantasy sagas",
                                                             "semantic_focus": ["fantasy"],
                                                             "trajectory_signature": sig, "confidence": 0.8}))
                        self.assertTrue(rec["parse_ok"], rec)
                        rec = {**rec, "window_index": j, "interaction_sequence": w.items}
                        train_rows.append({**rec, "user_id": u, "precompute_id": len(train_rows)})
                        beh.append(rec)
                    test_rows.append({"user_id": u, "precompute_ok": True, "generated_behaviors": beh})
                (pre / "train_shared.jsonl").write_text("\n".join(json.dumps(r) for r in train_rows))
                (pre / "test_shared.jsonl").write_text("\n".join(json.dumps(r) for r in test_rows))

                E.encode_qwen = lambda texts, *a, **k: hash_embed(texts)
                V.QwenEncoder = FakeEncoder
                sys.argv = ["build_tree", "--input", str(pre / "train_shared.jsonl"), "--output-dir",
                            "trees/Books_tree", "--num-clusters", "6", "--min-support-users", "2",
                            "--min-support-occurrences", "2", "--min-jsd", "0.0"]
                build_tree.main()
                run.RANKER_FACTORY = lambda a: FakeRanker(parse_fn=parse)
                run.main(["--dataset", "Books", "--modes", "native,tree", "--run-dir", "rb", "--max-users", "10",
                          "--embedding-device", "cpu"])
                rows = [json.loads(x) for x in Path("rb/rankings.jsonl").read_text().splitlines()]
                self.assertEqual(len(rows), 10)
                for r in rows:
                    for m in ("native", "tree"):
                        self.assertEqual(len(r["rankings"][m]["ranked_item_ids"]), 20)
                    self.assertIn("history:", r["how"]["trajectory_signature"])
                    self.assertEqual(set(r["tree_state"]), {"state_id", "probability", "context"})
                prompt = Path("rb/prompt_example.txt").read_text()
                tree_prompt = prompt.split("====== tree ======")[1]
                self.assertIn("ADDITIONAL BEHAVIOR GUIDANCE", tree_prompt)
                self.assertIn("Prefers fantasy sagas", tree_prompt)
                self.assertEqual(prompt.count("CONTENT MATCH"), 2)
                summary = json.loads(Path("rb/summary.json").read_text())
                self.assertEqual(summary["rank_prompt_version"], "comemtree_list_v1_howtree_content1")
                self.assertEqual(summary["tree_dir"], "trees/Books_tree")
                self.assertTrue(summary["metrics"]["tree"] and summary["paired_bootstrap_tree_vs_native"])
                # an interrupted run continues; a finished one has nothing pending
                run.main(["--dataset", "Books", "--modes", "native,tree", "--run-dir", "rb", "--max-users", "10",
                          "--embedding-device", "cpu", "--resume"])
                self.assertEqual(len(Path("rb/rankings.jsonl").read_text().splitlines()), 10)
                with self.assertRaises(ValueError):
                    run.main(["--dataset", "Books", "--modes", "native,latest_how", "--run-dir", "rx"])
                # a latest window rejected by the mapping filter: the Tree query backs off to the root (no error)
                orig_map = V.ClusterStateVocabulary.map_users

                def rejected(self, by_user):
                    out = orig_map(self, by_user)
                    for ms in out.values():
                        ms[-1]["assignment_accepted"] = False
                    return out
                V.ClusterStateVocabulary.map_users = rejected
                try:
                    run.main(["--dataset", "Books", "--modes", "tree", "--run-dir", "rr", "--max-users", "4",
                              "--embedding-device", "cpu", "--tree-max-order", "2"])
                finally:
                    V.ClusterStateVocabulary.map_users = orig_map
                rows = [json.loads(x) for x in Path("rr/rankings.jsonl").read_text().splitlines()]
                self.assertEqual(len(rows), 4)
                for r in rows:
                    self.assertEqual(r["tree_state"]["context"], [])
                    self.assertIn("history:", r["how"]["trajectory_signature"])
            finally:
                run.RANKER_FACTORY = None
                V.QwenEncoder, E.encode_qwen, sys.argv = old_enc, old_q, old_argv
                os.chdir(old_cwd)


if __name__ == "__main__":
    unittest.main()
