"""Fast unit tests (CPU only, no LLM). Run: python -m pytest tests  (or python -m unittest)."""
from __future__ import annotations

import json
import math
import unittest
from pathlib import Path

import numpy as np

from bt4rec import taxonomy as tx
from bt4rec.behavior.windows import chunk_windows
from bt4rec.eval.metrics import metrics_from_ranks, paired_bootstrap
from bt4rec.ranking.parse import sanitize_ranking
from bt4rec.tree.assign import CompatibilityIndex, nearest_compatible_state, relabel_by_cosine
from bt4rec.tree.builder import (
    accumulate_contexts,
    build_context_records,
    build_reverse_tree,
    build_user_sequences,
    validate_tree_structure,
)
from bt4rec.tree.query import latest_accepted_state_suffix


class TaxonomyTest(unittest.TestCase):
    def test_punctuation_insensitive(self):
        self.assertEqual(tx.normalize_scope("same collection/series"), "same series")
        self.assertEqual(tx.normalize_scope("Same-Collection Series"), "same series")
        self.assertEqual(tx.normalize_mechanism("cross-category exploration"), "cross category exploration")
        self.assertEqual(tx.normalize_mechanism("Persistence."), "persistence")
        self.assertEqual(tx.normalize_direction("Deepening"), "deepen")

    def test_cluster_text_same_for_builder_and_inference(self):
        # Before the refactor the builder kept '/' -> different embedded text at test time.
        raw = {"mechanism": "Collection Expansion", "scope": "same collection/series",
               "direction": "deepen", "trajectory_signature": "  moves  deeper "}
        alias = dict(raw, scope="same collection series", trajectory_signature=None,
                     behavior_signature="moves deeper")
        text = tx.choose_cluster_text(raw, "structured_combined")
        self.assertEqual(text, "mechanism=collection expansion; scope=same series; "
                               "direction=deepen; trajectory=moves deeper")
        self.assertEqual(text, tx.choose_cluster_text(alias, "structured_combined"))

    def test_normalize_choice(self):
        self.assertEqual(tx.normalize_choice("cross category exploration", tx.MECHANISMS, "mechanism"),
                         "cross-category exploration")
        with self.assertRaises(ValueError):
            tx.normalize_choice("teleportation", tx.MECHANISMS, "mechanism")


class AssignTest(unittest.TestCase):
    def test_acceptance_rules(self):
        scores = np.array([0.9, 0.89, 0.2, 0.95])
        a = nearest_compatible_state(scores, [0, 1, 2], 0.55, 0.02)
        self.assertEqual((a.best_index, a.second_index), (0, 1))
        self.assertFalse(a.accepted)
        self.assertEqual(a.reasons, ["low_margin"])
        b = nearest_compatible_state(scores, [2], 0.55, 0.02)  # single-state bucket: no margin
        self.assertEqual(b.reasons, ["low_similarity"])
        c = nearest_compatible_state(scores, [0, 3], 0.55, 0.02)
        self.assertTrue(c.accepted)
        self.assertEqual(c.best_index, 3)

    def test_compatibility_index(self):
        rows = [{"behavior_bucket_key": ["persistence"]}, {"behavior_bucket_key": ["Shifting"]},
                {"behavior_bucket_key": ["persistence"]}]
        idx = CompatibilityIndex(rows, "constrained", "mechanism")
        self.assertEqual(idx.candidates({"mechanism": "Persistence"}), ([0, 2], True))
        self.assertEqual(idx.candidates({"mechanism": "unknown"}), ([0, 1, 2], False))
        g = CompatibilityIndex(rows, "global", "mechanism")
        self.assertEqual(g.candidates({"mechanism": "unknown"}), ([0, 1, 2], True))

    def test_relabel_matches_test_time_rule(self):
        rng = np.random.default_rng(0)
        emb = rng.normal(size=(30, 8)).astype(np.float32)
        emb /= np.linalg.norm(emb, axis=1, keepdims=True)
        centers = rng.normal(size=(4, 8)).astype(np.float32)
        centers /= np.linalg.norm(centers, axis=1, keepdims=True)
        meta = {0: {"behavior_bucket_key": ["a"]}, 1: {"behavior_bucket_key": ["a"]},
                2: {"behavior_bucket_key": ["b"]}, 3: {"behavior_bucket_key": ["b"]}}
        mems = [{"mechanism": "a" if i % 2 else "b"} for i in range(30)]
        labels = relabel_by_cosine(mems, emb, centers, meta, "constrained", "mechanism")
        idx = CompatibilityIndex([meta[i] for i in range(4)], "constrained", "mechanism")
        for i, m in enumerate(mems):
            cand, _ = idx.candidates(m)
            self.assertEqual(labels[i], nearest_compatible_state(emb[i] @ centers.T, cand, -1, -1).best_index)


class WindowTest(unittest.TestCase):
    def test_last_window_overlaps(self):
        valid = [(i, {"item_id": str(i)}) for i in range(8)]
        wins = chunk_windows("u", valid, 3)
        self.assertEqual([w.positions for w in wins], [[0, 1, 2], [3, 4, 5], [5, 6, 7]])


def _toy_tree(collapse: bool):
    # memories: 4 users, each A,B,B,C with all assignments accepted
    mems, idx_to_state = [], {}
    for u in range(4):
        for t, s in enumerate(["A", "B", "B", "C"]):
            idx_to_state[len(mems)] = s
            mems.append({"user_id": f"u{u}", "window_index": t, "_row_idx": len(mems),
                         "memory_id": f"m{len(mems)}"})
    seqs = build_user_sequences(mems, idx_to_state, collapse_consecutive=collapse)
    stats = accumulate_contexts(seqs, max_order=3, max_evidence=2, seed=0)
    rows = [{"state_id": s, "canonical_text": s, "mechanism": "m", "scope": "s", "direction": "d"}
            for s in "ABC"]
    recs = build_context_records(stats, rows, "user_normalized", 5.0, 2, 2, 0.05, True, 0)
    tree = build_reverse_tree(recs)
    validate_tree_structure(tree, recs)
    return tree


class TreeTest(unittest.TestCase):
    def test_suffix_respects_rejections_and_collapse(self):
        maps = [{"state_id": "A", "assignment_accepted": True},
                {"state_id": "X", "assignment_accepted": False},
                {"state_id": "B", "assignment_accepted": True},
                {"state_id": "B", "assignment_accepted": True}]
        self.assertEqual(latest_accepted_state_suffix(maps), ["B", "B"])
        self.assertEqual(latest_accepted_state_suffix(maps, collapse_consecutive=True), ["B"])

    def test_tree_counts(self):
        tree = _toy_tree(collapse=False)
        node_b = tree["nodes"][tree["nodes"]["ROOT"]["children"]["B"]]
        self.assertEqual(node_b["occurrence_next_counts"], {"B": 4, "C": 4})
        tree_c = _toy_tree(collapse=True)
        node_b = tree_c["nodes"][tree_c["nodes"]["ROOT"]["children"]["B"]]
        self.assertEqual(node_b["occurrence_next_counts"], {"C": 4})  # no self-transitions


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
            for key in ("dataset", "history_size", "tree_dir"):
                self.assertIn(key, cfg, p.name)


class ModePromptTest(unittest.TestCase):
    """Section 2 (WHAT) / section 3 (HOW) of every ranking condition."""

    def _item(self):
        c = [{"item_id": f"i{k}", "title": f"T{k}", "category": "Pop"} for k in range(4)]
        latest = {"recommendation_behavior": "Prefers jazz albums", "semantic_focus": ["jazz"]}
        how = lambda tag: {"mechanism": "deepening", "scope": "same creator",  # noqa: E731
                           "trajectory_signature": f"how-{tag}"}
        return {"history_items": c[:2], "candidate_items": c, "latest_behavior": latest,
                "recent3_behaviors": [latest, latest],
                "hows": {k: how(k) for k in ("latest_how", "tree", "random_how",
                                             "global_continuation", "pmn", "oracle")}}

    def test_sections(self):
        from bt4rec.inference.constants import AB_MODES
        from bt4rec.ranking.modes import mode_prompt, requested_modes
        item = self._item()
        expect = {  # mode -> (WHAT shown, HOW tag shown)
            "native": (False, None), "latest_what_only": (True, None),
            "latest_how_only": (False, "latest_how"), "tree": (True, "tree"), "tree_v2": (True, "tree"),
            "random_how_only": (False, "random_how"), "global_continuation": (True, "global_continuation"),
            "pmn": (True, "pmn"), "oracle": (True, "oracle"),
        }
        self.assertEqual(set(expect), set(AB_MODES))
        for mode, (what, how) in expect.items():
            p = mode_prompt(mode, item)
            self.assertEqual("Prefers jazz albums" in p, what, mode)
            for tag in item["hows"]:
                self.assertEqual(f"how-{tag}" in p, tag == how, (mode, tag))
            self.assertEqual("RECENT OBSERVED BEHAVIORS" in p, mode == "tree_v2", mode)
            self.assertEqual(p.count("OUTPUT REQUIREMENTS"), 1)
        with self.assertRaises(ValueError):
            requested_modes("tree,tree_stay")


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


if __name__ == "__main__":
    unittest.main()


class HowV2Test(unittest.TestCase):
    """HOW v2 extraction parsing, CoMemTree v2 scoring and the run_v2 prompts / ranking loop (no LLM)."""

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
        from bt4rec.tree.comemtree_v2 import StateTree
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
        from bt4rec.cli import run_v2, score_tree_v2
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

                score_tree_v2.main(["--dataset", "CDs", "--ks", "2,3", "--max-order", "2"])
                scores = json.loads(Path("results/how_v2_scores_CDs.json").read_text())
                self.assertEqual(set(scores["users"]), set(users))
                self.assertEqual(len(scores["users"][users[0]]["tree"]), 20)

                run_v2.RANKER_FACTORY = lambda a: FakeRanker(parse_fn=parse)
                modes = "how2,how2_latest,how2_global,how2_tree,how2_state_text"
                run_v2.main(["--dataset", "CDs", "--modes", modes, "--run-dir", "r", "--max-users", "10"])
                rows = [json.loads(x) for x in Path("r/rankings.jsonl").read_text().splitlines()]
                self.assertEqual(len(rows), 10)
                for r in rows:
                    self.assertEqual(len(r["rankings"]["how2_tree"]["ranked_item_ids"]), 20)
                    self.assertEqual(len(r["shortlists"]["how2_tree"]), 10)
                prompt = Path("r/prompt_example.txt").read_text()
                self.assertIn("LISTED BEST FIRST", prompt)
                self.assertIn("predicted_next_behavior", prompt)
                self.assertTrue(json.loads(Path("r/summary.json").read_text())["metrics"]["how2_tree"])
            finally:
                run_v2.RANKER_FACTORY = None
                os.chdir(old)
