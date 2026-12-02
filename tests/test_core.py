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
            for key in ("dataset", "history_size", "window_size", "eval_users", "candidate_file"):
                self.assertIn(key, cfg, p.name)
            self.assertTrue(cfg.get("how_dir") or cfg.get("how_v2_dir"), p.name)
            self.assertIn(cfg.get("how", "v2"), ("v2", "ctx"), p.name)
            self.assertIn(cfg.get("tree", "score"), ("score", "how"), p.name)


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


class BooksHowTest(unittest.TestCase):
    """HOW ctx memories (bt4rec.behavior.how_ctx) + V1 Tree + content-rule template (Books; CDs / Video_Games)."""

    def test_slots_labels_and_fallback(self):
        from bt4rec.behavior import how_ctx as B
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
        from bt4rec.behavior import how_ctx as B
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

    def test_gemma_use_how(self):
        from bt4rec.behavior import gemma
        try:
            gemma.use_how("ctx", "Books")
            self.assertTrue(gemma.PROMPT_VERSION.endswith("_books_ctx_v3c_ctx1"))
            self.assertEqual(gemma.ACCEPTED_VERSIONS, (gemma.PROMPT_VERSION,))
            gemma.use_how("books", "Books")   # old name
            self.assertTrue(gemma.PROMPT_VERSION.endswith("_books_ctx_v3c_ctx1"))
            gemma.use_how("ctx", "Video_Games")
            self.assertTrue(gemma.PROMPT_VERSION.endswith("_games_ctx_v1_ctx1"))
            gemma.use_how("ctx", "CDs")
            self.assertTrue(gemma.PROMPT_VERSION.endswith("_music_ctx_v1_ctx1"))
            with self.assertRaises(ValueError):
                gemma.use_how("ctx", "ML")
        finally:
            gemma.use_how("v2")
        self.assertTrue(gemma.PROMPT_VERSION.endswith("_how_v2"))

    def test_content_rule_prompt(self):
        from bt4rec.ranking.prompts import build_rank_prompt, controlled_prompt
        c = [{"title": f"T{k}", "category": "Books"} for k in range(4)]
        latest = {"recommendation_behavior": "Prefers fantasy sagas", "semantic_focus": ["fantasy"]}
        how = {"mechanism": "persistence", "scope": "same subcategory",
               "trajectory_signature": "history: same; topic: same; series: none; side: fiction"}
        off = controlled_prompt(c[:2], c, latest, how)
        on = controlled_prompt(c[:2], c, latest, how, content_rule=True)
        self.assertIn("tie-breaking evidence", off)
        self.assertNotIn("CONTENT MATCH", off)
        self.assertIn("CONTENT MATCH", on)
        self.assertNotIn("tie-breaking evidence", on)
        self.assertIn("ADDITIONAL BEHAVIOR GUIDANCE", on)
        self.assertIn("history: same; topic: same", on)
        self.assertIn("Candidate input order is RANDOM", on)
        native = build_rank_prompt(history_items=c[:2], candidate_items=c, latest_behavior=None,
                                   predicted_transition=None, content_rule=True)
        self.assertIn("CONTENT MATCH", native)
        self.assertNotIn("Prefers fantasy sagas", native)

    def test_end_to_end_v1_tree_and_ranking(self):
        import os
        import sys
        import tempfile

        import bt4rec.tree.embeddings as E
        import bt4rec.tree.vocab as V
        from bt4rec.behavior import how_ctx as B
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
                pre = Path("precomputed/Books_how_books")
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
                            "trees/Books_how_books", "--num-clusters", "6", "--min-support-users", "2",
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
                    self.assertIsNone(r["tree_shortlist"])
                prompt = Path("rb/prompt_example.txt").read_text()
                tree_prompt = prompt.split("====== tree ======")[1]
                self.assertIn("ADDITIONAL BEHAVIOR GUIDANCE", tree_prompt)
                self.assertIn("Prefers fantasy sagas", tree_prompt)
                self.assertNotIn("LISTED BEST FIRST", tree_prompt)
                self.assertEqual(prompt.count("CONTENT MATCH"), 2)
                summary = json.loads(Path("rb/summary.json").read_text())
                self.assertEqual(summary["tree"], "how")
                self.assertTrue(summary["rank_prompt_version"].endswith("_howtree_content1"))
                self.assertTrue(summary["metrics"]["tree"] and summary["paired_bootstrap_tree_vs_native"])
                # the V1 Tree on another dataset, without the content rule (CLI overrides of the config)
                run.main(["--dataset", "Books", "--modes", "tree", "--run-dir", "rc", "--max-users", "5",
                          "--embedding-device", "cpu", "--no-content-rule", "--tree-max-order", "2"])
                s2 = json.loads(Path("rc/summary.json").read_text())
                self.assertTrue(s2["rank_prompt_version"].endswith("_howtree"))
                self.assertNotIn("CONTENT MATCH", Path("rc/prompt_example.txt").read_text())
                # ablations: the HOW of the latest window / of its Tree state, in the tree-mode template
                run.main(["--dataset", "Books", "--modes", "tree,latest_how,latest_state", "--run-dir", "rl",
                          "--max-users", "6", "--embedding-device", "cpu"])
                rows = [json.loads(x) for x in Path("rl/rankings.jsonl").read_text().splitlines()]
                self.assertEqual(len(rows), 6)
                for r in rows:
                    self.assertEqual(set(r["rankings"]), {"tree", "latest_how", "latest_state"})
                    for k in ("latest_how", "latest_state"):
                        self.assertIn("history:", r[k]["trajectory_signature"])
                    self.assertEqual(r["latest_how"]["trajectory_signature"],
                                     test_rows[[t["user_id"] for t in test_rows].index(r["user_id"])]
                                     ["generated_behaviors"][-1]["trajectory_signature"])
                prompt = Path("rl/prompt_example.txt").read_text()
                self.assertEqual(prompt.count("3) ADDITIONAL BEHAVIOR GUIDANCE"), 3)
                s3 = json.loads(Path("rl/summary.json").read_text())
                self.assertIsNone(s3["tree_minus_native"])
                self.assertEqual(set(s3["paired_bootstrap_tree_vs"]), {"latest_how", "latest_state"})
                # a latest window rejected by the mapping filter: the Tree backs off to the root (no error),
                # latest_state is still the nearest state of that window
                orig_map = V.ClusterStateVocabulary.map_users
                def rejected(self, by_user):
                    out = orig_map(self, by_user)
                    for ms in out.values():
                        ms[-1]["assignment_accepted"] = False
                    return out
                V.ClusterStateVocabulary.map_users = rejected
                try:
                    run.main(["--dataset", "Books", "--modes", "tree,latest_state", "--run-dir", "rr",
                              "--max-users", "4", "--embedding-device", "cpu"])
                finally:
                    V.ClusterStateVocabulary.map_users = orig_map
                rows = [json.loads(x) for x in Path("rr/rankings.jsonl").read_text().splitlines()]
                self.assertEqual(len(rows), 4)
                for r in rows:
                    self.assertEqual(r["tree_state"]["context"], [])
                    self.assertIn("history:", r["how"]["trajectory_signature"])
                    self.assertIn("history:", r["latest_state"]["trajectory_signature"])
                with self.assertRaises(ValueError):  # the ablations need the V1 Tree
                    run.main(["--dataset", "Books", "--modes", "latest_how", "--tree-kind", "score",
                              "--run-dir", "rx", "--max-users", "2"])
            finally:
                run.RANKER_FACTORY = None
                V.QwenEncoder, E.encode_qwen, sys.argv = old_enc, old_q, old_argv
                os.chdir(old_cwd)

if __name__ == "__main__":
    unittest.main()
