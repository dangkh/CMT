"""
CoMemTree ranking: rank the 20 frozen candidates of every evaluation user, one Qwen2.5 list-ranking call per
user and mode.

Modes (--modes)
---------------
  native  history and candidates only (LLMRank); needs neither behaviour memories nor scores
  tree    CoMemTree. How the collaborative tree enters the prompt depends on `tree` in the dataset config:
          score (CDs, Video_Games; CoMemTree v2): the prompt shows the user's latest window (WHAT and HOW v2);
                the top --shortlist candidates by the collaborative tree score are LISTED BEST FIRST, the LLM
                ranks them, and the other candidates follow in score order
          how   (Books; V1 Tree): the latest window is mapped to its behaviour state, the V1 Tree
                (bt4rec.cli.build_tree) predicts the next state, and its HOW is shown next to the latest WHAT
                in the paper's template; all candidates in the frozen order
          `content_rule: true` (Books) adds the content-match rule to the template of every mode
  latest_how    tree=how ablation: the HOW of the user's latest window itself (no Tree, no transition)
  latest_state  tree=how ablation: the HOW of the Tree state of the latest window (the state, no transition)
                both use the tree-mode template with that HOW in place of the predicted one

Inputs
------
--precomputed-behaviors  behaviour memories, <how_dir>/test_shared.jsonl (bt4rec.cli.precompute)
--cand-scores            tree=score: candidate scores, results/tree_scores_<dataset>.json (bt4rec.cli.score_tree)
--tree-dir               tree=how: the V1 Tree, `tree_dir` of the dataset config (bt4rec.cli.build_tree)

    python -m bt4rec.cli.run --dataset Video_Games --modes native,tree
"""
from __future__ import annotations

import argparse
import gc
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from tqdm.auto import tqdm

from bt4rec.behavior import how_v2 as H
from bt4rec.common.io import append_jsonl, dump_json, load_json, load_user_ids_file, processed_users_from_jsonl, read_jsonl
from bt4rec.common.seeding import set_seed
from bt4rec.config import how_dir, load_dataset_config, tree_kind
from bt4rec.data.behavior_cache import latest_behavior_view, load_precomputed_behaviors
from bt4rec.data.candidates import get_candidates_for_user, load_candidate_file
from bt4rec.data.items import as_str_list, get_item_info, normalize_items
from bt4rec.eval.metrics import aggregate_mode, metric_gain, paired_bootstrap, target_rank
from bt4rec.guidance.sources import how_only
from bt4rec.ranking.prompts import build_rank_prompt, controlled_prompt, ordered_shortlist_prompt

SCHEMA_VERSION = 'bt4rec_comemtree_v1'
RANK_PROMPT_VERSION = 'comemtree_list_v1'
MODES = ('native', 'tree', 'latest_how', 'latest_state')
LATEST_MODES = ('latest_how', 'latest_state')  # tree=how ablations: a HOW without the Tree transition
RANKER_FACTORY = None  # tests: callable(args) -> object with rank_jobs() / stats()


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset', required=True, help='CDs | Video_Games | Books | ML (configs/datasets/*.yaml)')
    p.add_argument('--modes', default='native,tree',
                   help='comma list of: native, tree, latest_how, latest_state (the last two: tree=how only)')
    p.add_argument('--data-root', default='data')
    p.add_argument('--precomputed-behaviors', default=None,
                   help='default: <how_dir of the dataset config>/test_shared.jsonl')
    p.add_argument('--cand-scores', default=None, help='tree=score: default results/tree_scores_<dataset>.json')
    p.add_argument('--tree-dir', default=None, help='tree=how: the V1 Tree (default: tree_dir of the dataset config)')
    p.add_argument('--tree-kind', choices=['score', 'how'], default=None,
                   help='override `tree` of the dataset config (e.g. how = the V1 Tree on CDs / Video_Games)')
    p.add_argument('--content-rule', action=argparse.BooleanOptionalAction, default=None,
                   help='override `content_rule` of the dataset config')
    p.add_argument('--tree-max-order', type=int, default=0,
                   help='tree=how: longest context used by the V1 Tree query (0 = the Tree max order)')
    p.add_argument('--embedding-device', choices=['auto', 'cpu', 'cuda'], default='auto',
                   help='tree=how: device of the encoder that maps the latest windows to Tree states')
    p.add_argument('--shortlist', type=int, default=10, help='candidates listed best first in the tree mode')
    p.add_argument('--template', choices=['hist', 'paper'], default='hist',
                   help='hist: the item history is the primary evidence; paper: the latest WHAT is the anchor')
    p.add_argument('--user-ids-file', default=None)
    p.add_argument('--candidate-file', default=None)
    p.add_argument('--history-size', type=int, default=None)
    p.add_argument('--start-user', type=int, default=0)
    p.add_argument('--max-users', type=int, default=1000)
    p.add_argument('--model', default='Qwen/Qwen2.5-7B-Instruct')
    p.add_argument('--max-seq-length', type=int, default=8192)
    p.add_argument('--load-in-4bit', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--rank-max-new-tokens', type=int, default=1024)
    p.add_argument('--temperature', type=float, default=0.0)
    p.add_argument('--llm-batch-size', type=int, default=8)
    p.add_argument('--output-root', default='results/comemtree')
    p.add_argument('--run-dir', default=None)
    p.add_argument('--resume', action='store_true', help='continue an interrupted run in --run-dir')
    p.add_argument('--prompts-only', action='store_true', help='write the prompts, skip the LLM')
    p.add_argument('--seed', type=int, default=42)
    return p.parse_args(argv)


def mode_prompt(mode: str, rec: dict, template: str, kind: str = 'score', content_rule: bool = False) -> str:
    h, c = rec['history_items'], rec['candidate_items']
    if mode == 'native':
        return build_rank_prompt(history_items=h, candidate_items=c, latest_behavior=None, predicted_transition=None,
                                 content_rule=content_rule)
    if mode == 'tree' and kind == 'how':  # V1 Tree: predicted HOW next to the latest WHAT, frozen candidate order
        return controlled_prompt(h, c, rec['latest_behavior'], rec['how'], content_rule=content_rule)
    if mode in LATEST_MODES and kind == 'how':  # same template, the HOW without the Tree transition
        return controlled_prompt(h, c, rec['latest_behavior'], rec[mode], content_rule=content_rule)
    if mode == 'tree':
        return ordered_shortlist_prompt(h, [c[i] for i in rec['shown']], rec['latest_behavior'], rec['how'], template)
    raise ValueError(f'Unknown mode {mode!r}')


def how_tree_guidance(tree_dir: str, behaviors_by_user: dict, device: str, max_order: int = 0) -> dict:
    """tree=how: map every user's windows to the V1 Tree states (same text / rule as the Tree build), query the
    deepest supported context and return user -> {how, state_id, probability, context}."""
    from bt4rec.tree.query import ReverseBehaviorTree, latest_accepted_state_suffix
    from bt4rec.tree.vocab import ClusterStateVocabulary
    d = Path(tree_dir)
    states_json = d / 'behavior_states.json'
    for f in (states_json, d / 'behavior_state_embeddings.npy', d / 'behavior_tree.json'):
        if not f.is_file():
            raise FileNotFoundError(f'Missing V1 Tree file {f}: run bash scripts/02_comemtree.sh <dataset> tree')
    aq = load_json(states_json).get('metadata', {}).get('cluster_quality', {}).get('assignment_quality', {})
    vocab = ClusterStateVocabulary(states_json=str(states_json), state_embeddings_npy=str(d / 'behavior_state_embeddings.npy'),
                                   embedding_model=None, embedding_device=device, embedding_batch_size=128,
                                   cluster_text_field=None, min_similarity=None, min_margin=None,
                                   respect_mapping_filter=not bool(aq.get('keep_ambiguous_assignments', False)))
    try:
        mapped = vocab.map_users(behaviors_by_user)
        tree = ReverseBehaviorTree(str(d / 'behavior_tree.json'), vocab)
        out = {}
        for uid in behaviors_by_user:
            suffix = latest_accepted_state_suffix(mapped.get(uid, []), collapse_consecutive=tree.collapse_consecutive_states)
            pred = tree.query(suffix, top_next=1, max_query_order=max_order).get('predicted_next_states', [])
            if not pred:
                raise ValueError(f'{uid}: the Tree query yielded no next state')
            # latest_state ablation: the nearest state of the latest window, accepted by the mapping filter or not
            # (a rejected latest window leaves an empty suffix: the Tree query then backs off to the root)
            latest = mapped.get(uid) or []
            out[uid] = {'how': how_only(pred[0]), 'state_id': pred[0].get('state_id'),
                        'probability': pred[0].get('probability'), 'context': suffix,
                        'latest_state': how_only(vocab.state_evidence(latest[-1]['state_id'])) if latest else None}
        return out
    finally:
        vocab.release_encoder()


def main(argv=None) -> None:
    a = parse_args(argv)
    cfg = load_dataset_config(a.dataset)
    ds = cfg['dataset']
    modes = [m.strip() for m in a.modes.split(',') if m.strip()]
    if not modes or set(modes) - set(MODES) or len(set(modes)) != len(modes):
        raise ValueError(f'--modes must be distinct values of {MODES}; got {modes}')
    if set(modes) & set(LATEST_MODES) and (a.tree_kind or tree_kind(cfg)) != 'how':
        raise ValueError(f'--modes {LATEST_MODES} need the V1 Tree (tree=how; --tree-kind how)')
    set_seed(a.seed)
    hs = a.history_size or int(cfg.get('history_size', 20))
    pre = how_dir(cfg)
    kind = a.tree_kind or tree_kind(cfg)
    content_rule = bool(cfg.get('content_rule', False)) if a.content_rule is None else a.content_rule
    prompt_version = RANK_PROMPT_VERSION + ('_howtree' if kind == 'how' else '') + ('_content1' if content_rule else '')
    tree_dir = a.tree_dir or cfg.get('tree_dir') or f'trees/{ds}'
    behaviors_path = a.precomputed_behaviors or f'{pre}/test_shared.jsonl'
    items = normalize_items(load_json(f'{a.data_root}/{ds}/items.json'))
    sequences = {str(k): v for k, v in load_json(f'{a.data_root}/{ds}/user_sequences.json').items()}
    frozen = load_candidate_file(a.candidate_file or cfg['candidate_file'])
    users = load_user_ids_file(a.user_ids_file or cfg['eval_users'])[a.start_user:]
    if a.max_users > 0:
        users = users[:a.max_users]
    use_tree = any(m != 'native' for m in modes)  # every mode but native needs the behaviour memories
    test_cache, scores = {}, {}
    if use_tree:
        test_cache = load_precomputed_behaviors(behaviors_path)
        has_memory = ((lambda b: bool(b) and bool(b[-1].get('trajectory_signature'))) if kind == 'how'
                      else (lambda b: bool(b) and bool(H.steps_of(b[-1]))))
        lacking = [u for u in users if u not in test_cache or not has_memory(test_cache[u]['generated_behaviors'])]
        if lacking:
            raise ValueError(f'{len(lacking)} users have no behaviour memory in {behaviors_path} '
                             f'(first={lacking[:3]}): run python -m bt4rec.cli.precompute')
        if kind == 'score':
            path = a.cand_scores or f'results/tree_scores_{ds}.json'
            scores = load_json(path)['users']
            missing = [u for u in users if u not in scores]
            if missing:
                raise ValueError(f'{len(missing)} users have no candidate scores in {path} (first={missing[:3]}): '
                                 'run python -m bt4rec.cli.score_tree')

    stamp = datetime.now(ZoneInfo('Australia/Sydney')).strftime('%Y%m%d_%H%M%S')
    run_dir = Path(a.run_dir) if a.run_dir else Path(a.output_root) / f'{ds}_{len(users)}_{stamp}'
    if run_dir.exists() and not a.resume:
        raise FileExistsError(f'Output run dir exists: {run_dir} (use --resume)')
    run_dir.mkdir(parents=True, exist_ok=True)
    config = dict(vars(a))
    manifest = run_dir / 'run_manifest.json'
    if a.resume and manifest.is_file():
        old = load_json(manifest)['config']
        keep = ('modes', 'shortlist', 'template', 'cand_scores', 'tree_dir', 'tree_kind', 'content_rule',
                'tree_max_order', 'precomputed_behaviors', 'history_size', 'model')
        if any(old.get(k) != config.get(k) for k in keep):
            raise ValueError('Cannot resume: the configuration changed')
    else:
        dump_json(manifest, {'config': config, 'created_at_sydney': stamp, 'users': len(users),
                             'tree': kind, 'tree_dir': tree_dir if use_tree and kind == 'how' else None,
                             'content_rule': content_rule, 'rank_prompt_version': prompt_version,
                             'precomputed_behaviors': behaviors_path if use_tree else None})
    path = run_dir / 'rankings.jsonl'
    done = processed_users_from_jsonl(path, SCHEMA_VERSION, prompt_version) if a.resume else set()
    pending = [u for u in users if u not in done]
    print(f'[RUN] {run_dir} | users={len(users)} pending={len(pending)} modes={modes} tree={kind} '
          f'content_rule={content_rule}', flush=True)
    guidance = {}
    if use_tree and kind == 'how' and pending:
        guidance = how_tree_guidance(tree_dir, {u: test_cache[u]['generated_behaviors'] for u in pending},
                                     a.embedding_device, a.tree_max_order)
        depth = Counter(len(g['context']) for g in guidance.values())
        print(f'[TREE] {tree_dir}: next-state predictions for {len(guidance)} users; context lengths {dict(sorted(depth.items()))}',
              flush=True)

    prepared = []
    for uid in tqdm(pending, desc='Prepare prompts', unit='user'):
        seq = sequences[uid]
        cand_ids, targets = get_candidates_for_user(uid, seq, {}, frozen, a.seed)
        if len(targets) != 1:
            raise ValueError(f'{uid}: the frozen protocol expects one held-out test target')
        hids = as_str_list(seq.get('train'))[-hs:]
        hist = [get_item_info(x, items) for x in hids]
        rec = {'user_id': uid, 'candidate_ids': cand_ids, 'targets': targets, 'history_items': hist,
               'candidate_items': [get_item_info(x, items) for x in cand_ids]}
        if use_tree and kind == 'how':
            rec['latest_behavior'] = latest_behavior_view(test_cache[uid]['generated_behaviors'])
            rec['how'] = guidance[uid]['how']
            rec['tree_state'] = {k: guidance[uid][k] for k in ('state_id', 'probability', 'context')}
            rec['latest_how'] = how_only(test_cache[uid]['generated_behaviors'][-1])
            rec['latest_state'] = guidance[uid]['latest_state']
        elif use_tree:
            behaviors = test_cache[uid]['generated_behaviors']
            cs = scores[uid]
            if [str(x) for x in cs['cands']] != [str(x) for x in cand_ids]:
                raise ValueError(f'{uid}: --cand-scores candidates differ from the frozen candidates')
            rec['latest_behavior'] = latest_behavior_view(behaviors)
            rec['how'] = H.render_personal(H.steps_of(behaviors[-1]), hids, [str(x.get('title', '')) for x in hist])
            rec['score'] = cs['tree']
            rec['shown'] = sorted(range(len(cs['tree'])), key=lambda i: (-cs['tree'][i], i))[:a.shortlist]
        rec['prompts'] = {m: mode_prompt(m, rec, a.template, kind, content_rule) for m in modes}
        prepared.append(rec)
    if not prepared:
        print('[RESUME] no pending users', flush=True)
        return
    ex = prepared[0]
    (run_dir / 'prompt_example.txt').write_text(
        '\n'.join([f'Dataset: {ds}', f'User: {ex["user_id"]}'] +
                  sum(([f'\n{"=" * 18} {m} {"=" * 18}', p] for m, p in ex['prompts'].items()), [])) + '\n',
        encoding='utf8')
    if a.prompts_only:
        print(f'[PROMPTS-ONLY] {run_dir}/prompt_example.txt', flush=True)
        return

    if RANKER_FACTORY is not None:  # tests
        ranker = RANKER_FACTORY(a)
    else:
        import torch
        from bt4rec.llm.ranker import LocalQwenRanker
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        ranker = LocalQwenRanker(a.model, a.max_seq_length, a.load_in_4bit, a.rank_max_new_tokens, a.temperature,
                                 a.seed)
    ranked = {}
    for m in modes:
        print(f'[RANK] {m}: {len(prepared)} users; batch={a.llm_batch_size}', flush=True)
        shortlist = m == 'tree' and kind == 'score'
        jobs = [{'prebuilt_prompt': r['prompts'][m],
                 'candidate_items': ([r['candidate_items'][i] for i in r['shown']] if shortlist
                                     else r['candidate_items'])} for r in prepared]
        ranked[m] = ranker.rank_jobs(jobs, batch_size=a.llm_batch_size, call_type=m, max_retries=0)
    for i, rec in enumerate(prepared):
        ranks = {}
        for m in modes:
            ordered, meta = ranked[m][i]
            if m == 'tree' and kind == 'score':
                # the LLM's order over the shortlist, then the remaining candidates by the tree score
                sub = [rec['candidate_ids'][j] for j in rec['shown']]
                head = list(dict.fromkeys(sub[k - 1] for k in (meta.get('parsed_candidate_order_1based') or [])
                                          if 1 <= k <= len(sub)))
                rest = sorted((j for j, x in enumerate(rec['candidate_ids']) if x not in set(head)),
                              key=lambda j: (-rec['score'][j], j))
                ordered = head + [rec['candidate_ids'][j] for j in rest]
                meta = {**meta, 'fill': 'tree_score_order', 'shown': len(sub), 'returned': len(head)}
            ranks[m] = {'ranked_item_ids': ordered, 'target_rank': target_rank(ordered, rec['targets'][0]), **meta}
        append_jsonl(path, {'schema_version': SCHEMA_VERSION, 'rank_prompt_version': prompt_version,
                            'user_id': rec['user_id'], 'ground_truth_item_ids': rec['targets'],
                            'candidate_item_ids': rec['candidate_ids'], 'history_items': rec['history_items'],
                            'latest_observed_behavior': rec.get('latest_behavior'), 'how': rec.get('how'),
                            'tree_state': rec.get('tree_state'), 'tree_shortlist': rec.get('shown'),
                            'latest_how': rec.get('latest_how'), 'latest_state': rec.get('latest_state'),
                            'rankings': ranks})

    rows = [r for r in read_jsonl(path) if r.get('schema_version') == SCHEMA_VERSION]
    counts = Counter(str(r['user_id']) for r in rows)
    if any(v != 1 for v in counts.values()) or set(counts) != set(users):
        raise ValueError(f'Unexpected completed cohort: users={len(counts)}, expected={len(users)}')
    metric_all = {m: aggregate_mode(rows, m, False) for m in modes}
    both = {'native', 'tree'} <= set(modes)
    summary = {'schema_version': SCHEMA_VERSION, 'rank_prompt_version': prompt_version, 'dataset': ds,
               'modes': modes, 'num_users': len(users), 'tree': kind, 'content_rule': content_rule,
               'template': a.template if kind == 'score' else 'paper',
               'shortlist': a.shortlist if kind == 'score' else None,
               'tree_dir': tree_dir if kind == 'how' else None,
               'metrics': metric_all, 'metrics_complete_only': {m: aggregate_mode(rows, m, True) for m in modes},
               'tree_minus_native': metric_gain(metric_all['tree'], metric_all['native']) if both else None,
               'paired_bootstrap_tree_vs_native': (paired_bootstrap(rows, 'tree', 'native',
                                                                    metrics=('NDCG@1', 'NDCG@5', 'Hit@5'),
                                                                    seed=a.seed) if both else None),
               'paired_bootstrap_tree_vs': ({m: paired_bootstrap(rows, 'tree', m, metrics=('NDCG@1', 'NDCG@5', 'Hit@5'),
                                                                 seed=a.seed) for m in modes if m != 'tree'}
                                            if 'tree' in modes else None),
               'parse_complete_rate': {m: sum(bool(r['rankings'][m].get('parse_complete')) for r in rows) / len(rows)
                                       for m in modes},
               'ranking_llm': ranker.stats(), 'config': config, 'run_dir': str(run_dir)}
    dump_json(run_dir / 'summary.json', summary)
    print('[RESULTS]', json.dumps({m: {k: round(v, 4) for k, v in (metric_all[m] or {}).items()
                                       if k in ('NDCG@1', 'NDCG@5', 'Hit@5')} for m in modes}, indent=2))
    print(f'Rankings: {path}\nSummary: {run_dir / "summary.json"}')


if __name__ == '__main__':
    main()
