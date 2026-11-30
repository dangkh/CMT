"""
CoMemTree with HOW v2: rank the frozen candidates of every evaluation user (one Qwen2.5 list-ranking call
per user and mode).

Inputs
------
--precomputed-behaviors  HOW v2 memories (bt4rec.cli.precompute --behavior-domain how_v2), test_shared.jsonl
--cand-scores            candidate scores of bt4rec.cli.score_tree_v2 (shortlist / state-text modes)

Every prompt has the same history (20 train items), the user's WHAT (latest window) and HOW v2 of the
latest window: for each of the user's latest items, which earlier history items it continues (by number
and title) and on which aspect, and what it opens.

Modes (--modes)
---------------
  how2             LLM + HOW v2, all 20 candidates in the frozen order (no collaborative memory)
  how2_tree        CoMemTree: the top-k candidates by the CoMemTree score, LISTED BEST FIRST
  how2_global      same prompt, order 0 score (global next-state distribution: transfer, no user state)
  how2_latest      same prompt, score of the user's own last state (no collaboration)
  how2_state_text  ablation: the top-3 predicted next states written as text, all 20 candidates, frozen order
The three shortlist modes differ ONLY in the score that orders the shortlist. After the LLM ranks the
shortlist, the remaining candidates follow in the same score order.

--template hist (default) makes the item history the primary evidence; --template paper keeps the
HOW v1 prompt (latest WHAT as the semantic anchor).

    python -m bt4rec.cli.run_v2 --dataset Video_Games --modes how2,how2_latest,how2_global,how2_tree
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
from bt4rec.config import load_dataset_config
from bt4rec.data.behavior_cache import latest_behavior_view, load_precomputed_behaviors
from bt4rec.data.candidates import get_candidates_for_user, load_candidate_file
from bt4rec.data.items import as_str_list, get_item_info, normalize_items
from bt4rec.eval.metrics import aggregate_mode, metric_gain, paired_bootstrap, target_rank
from bt4rec.ranking.prompts import controlled_hist_prompt, controlled_prompt, ordered_shortlist_prompt, state_text_prompt

SCHEMA_VERSION = 'bt4rec_comemtree_how_v2_v1'
RANK_PROMPT_VERSION = 'comemtree_how_v2_list_v1'
MODES = ('how2', 'how2_tree', 'how2_global', 'how2_latest', 'how2_state_text')
SHORTLIST_SOURCE = {'how2_tree': 'tree', 'how2_global': 'tree0', 'how2_latest': 'latest'}
SCORE_MODES = frozenset(SHORTLIST_SOURCE) | {'how2_state_text'}
RANKER_FACTORY = None  # tests: callable(args) -> object with rank_jobs() / stats()


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset', required=True, help='CDs | Video_Games | Books | ML (configs/datasets/*.yaml)')
    p.add_argument('--data-root', default='data')
    p.add_argument('--precomputed-behaviors', default=None,
                   help='default: <how_v2_dir of the dataset config>/test_shared.jsonl')
    p.add_argument('--cand-scores', default=None, help='default: results/how_v2_scores_<dataset>.json')
    p.add_argument('--modes', default='how2,how2_latest,how2_global,how2_tree')
    p.add_argument('--shortlist', type=int, default=10, help='candidates shown in the shortlist modes')
    p.add_argument('--template', choices=['hist', 'paper'], default='hist')
    p.add_argument('--reference-mode', default='how2_latest',
                   help='summary.json differences and paired bootstrap are against this mode (if run)')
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
    p.add_argument('--output-root', default='results/comemtree_v2')
    p.add_argument('--run-dir', default=None)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--prompts-only', action='store_true', help='write the prompts, skip the LLM')
    p.add_argument('--seed', type=int, default=42)
    return p.parse_args(argv)


def mode_prompt(mode: str, rec: dict, template: str) -> str:
    h, c, latest, how = rec['history_items'], rec['candidate_items'], rec['latest_behavior'], rec['how']
    build = controlled_hist_prompt if template == 'hist' else controlled_prompt
    if mode == 'how2':
        return build(h, c, latest, how)
    if mode in SHORTLIST_SOURCE:
        return ordered_shortlist_prompt(h, [c[i] for i in rec['shown'][mode]], latest, how, template)
    if mode == 'how2_state_text':
        return state_text_prompt(h, c, latest, how, rec['predicted_states'], template)
    raise ValueError(f'Unknown mode {mode!r}')


def main(argv=None) -> None:
    a = parse_args(argv)
    cfg = load_dataset_config(a.dataset)
    ds = cfg['dataset']
    modes = [m.strip() for m in a.modes.split(',') if m.strip()]
    unknown = sorted(set(modes) - set(MODES))
    if not modes or unknown or len(set(modes)) != len(modes):
        raise ValueError(f'--modes must be distinct values of {MODES}; got {modes}')
    set_seed(a.seed)
    hs = a.history_size or int(cfg.get('history_size', 20))
    pre = cfg.get('how_v2_dir') or f'precomputed/{ds}_how_v2'
    behaviors_path = a.precomputed_behaviors or f'{pre}/test_shared.jsonl'
    items = normalize_items(load_json(f'{a.data_root}/{ds}/items.json'))
    sequences = {str(k): v for k, v in load_json(f'{a.data_root}/{ds}/user_sequences.json').items()}
    test_cache = load_precomputed_behaviors(behaviors_path)
    frozen = load_candidate_file(a.candidate_file or cfg['candidate_file'])
    users = load_user_ids_file(a.user_ids_file or cfg['eval_users'])[a.start_user:]
    if a.max_users > 0:
        users = users[:a.max_users]
    scores, states = {}, {}
    if SCORE_MODES & set(modes):
        path = a.cand_scores or f'results/how_v2_scores_{ds}.json'
        obj = load_json(path)
        scores = obj['users']
        states = {int(s['id']): s.get('text') for s in obj.get('states', [])}
        missing = [u for u in users if u not in scores]
        if missing:
            raise ValueError(f'{len(missing)} users have no candidate scores in {path} (first={missing[:3]})')
    lacking = [u for u in users if u not in test_cache or not H.steps_of(test_cache[u]['generated_behaviors'][-1])]
    if lacking:
        raise ValueError(f'{len(lacking)} users have no HOW v2 memory in {behaviors_path} (first={lacking[:3]}): '
                         'run bt4rec.cli.precompute --behavior-domain how_v2')

    stamp = datetime.now(ZoneInfo('Australia/Sydney')).strftime('%Y%m%d_%H%M%S')
    run_dir = Path(a.run_dir) if a.run_dir else Path(a.output_root) / f'{ds}_{len(users)}_{a.template}_{stamp}'
    if run_dir.exists() and not a.resume:
        raise FileExistsError(f'Output run dir exists: {run_dir} (use --resume)')
    run_dir.mkdir(parents=True, exist_ok=True)
    config = {k: v for k, v in vars(a).items()}
    manifest = run_dir / 'run_manifest.json'
    if a.resume and manifest.is_file():
        old = load_json(manifest)['config']
        keep = ('modes', 'shortlist', 'template', 'cand_scores', 'precomputed_behaviors', 'history_size', 'model')
        if any(old.get(k) != config.get(k) for k in keep):
            raise ValueError('Cannot resume: the configuration changed')
    else:
        dump_json(manifest, {'config': config, 'created_at_sydney': stamp, 'users': len(users),
                             'precomputed_behaviors': behaviors_path})
    path = run_dir / 'rankings.jsonl'
    done = processed_users_from_jsonl(path) if a.resume else set()
    pending = [u for u in users if u not in done]
    print(f'[RUN] {run_dir} | users={len(users)} pending={len(pending)} modes={modes} template={a.template}', flush=True)

    order = lambda v: sorted(range(len(v)), key=lambda i: (-v[i], i))  # noqa: E731
    prepared = []
    for uid in tqdm(pending, desc='Prepare prompts', unit='user'):
        seq = sequences[uid]
        cand_ids, targets = get_candidates_for_user(uid, seq, {}, frozen, a.seed)
        if len(targets) != 1:
            raise ValueError(f'{uid}: the frozen protocol expects one held-out test target')
        hids = as_str_list(seq.get('train'))[-hs:]
        hist = [get_item_info(x, items) for x in hids]
        behaviors = test_cache[uid]['generated_behaviors']
        rec = {'user_id': uid, 'candidate_ids': cand_ids, 'targets': targets, 'history_items': hist,
               'candidate_items': [get_item_info(x, items) for x in cand_ids],
               'latest_behavior': latest_behavior_view(behaviors),
               'how': H.render_personal(H.steps_of(behaviors[-1]), hids, [str(x.get('title', '')) for x in hist]),
               'shown': {}, 'scores': {}}
        if SCORE_MODES & set(modes):
            cs = scores[uid]
            if [str(x) for x in cs['cands']] != [str(x) for x in cand_ids]:
                raise ValueError(f'{uid}: --cand-scores candidates differ from the frozen candidates')
            for m, key in SHORTLIST_SOURCE.items():
                if m in modes:
                    rec['scores'][m] = cs[key]
                    rec['shown'][m] = order(cs[key])[:a.shortlist]
            rec['predicted_states'] = [{'behavior': states.get(int(s)), 'probability': round(float(p), 3)}
                                       for s, p in cs.get('pred_states', [])]
        rec['prompts'] = {m: mode_prompt(m, rec, a.template) for m in modes}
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
        jobs = [{'prebuilt_prompt': r['prompts'][m],
                 'candidate_items': ([r['candidate_items'][i] for i in r['shown'][m]] if m in SHORTLIST_SOURCE
                                     else r['candidate_items'])} for r in prepared]
        ranked[m] = ranker.rank_jobs(jobs, batch_size=a.llm_batch_size, call_type=m, max_retries=0)
    for i, rec in enumerate(prepared):
        ranks = {}
        for m in modes:
            ordered, meta = ranked[m][i]
            if m in SHORTLIST_SOURCE:
                # the LLM's order over the shortlist, then the remaining candidates by the same score
                sc, shown = rec['scores'][m], rec['shown'][m]
                sub = [rec['candidate_ids'][j] for j in shown]
                head = list(dict.fromkeys(sub[k - 1] for k in (meta.get('parsed_candidate_order_1based') or [])
                                          if 1 <= k <= len(sub)))
                rest = sorted((j for j, x in enumerate(rec['candidate_ids']) if x not in set(head)),
                              key=lambda j: (-sc[j], j))
                ordered = head + [rec['candidate_ids'][j] for j in rest]
                meta = {**meta, 'fill': 'score_order', 'shown': len(shown), 'returned': len(head)}
            ranks[m] = {'ranked_item_ids': ordered, 'target_rank': target_rank(ordered, rec['targets'][0]), **meta}
        append_jsonl(path, {'schema_version': SCHEMA_VERSION, 'rank_prompt_version': RANK_PROMPT_VERSION,
                            'user_id': rec['user_id'], 'ground_truth_item_ids': rec['targets'],
                            'candidate_item_ids': rec['candidate_ids'], 'history_items': rec['history_items'],
                            'latest_observed_behavior': rec['latest_behavior'], 'how_v2': rec['how'],
                            'shortlists': rec['shown'], 'rankings': ranks})

    rows = [r for r in read_jsonl(path) if r.get('schema_version') == SCHEMA_VERSION]
    counts = Counter(str(r['user_id']) for r in rows)
    if any(v != 1 for v in counts.values()) or set(counts) != set(users):
        raise ValueError(f'Unexpected completed cohort: users={len(counts)}, expected={len(users)}')
    metric_all = {m: aggregate_mode(rows, m, False) for m in modes}
    ref = a.reference_mode if a.reference_mode in modes else None
    summary = {'schema_version': SCHEMA_VERSION, 'rank_prompt_version': RANK_PROMPT_VERSION, 'dataset': ds,
               'modes': modes, 'num_users': len(users), 'template': a.template, 'shortlist': a.shortlist,
               'metrics': metric_all, 'metrics_complete_only': {m: aggregate_mode(rows, m, True) for m in modes},
               'reference_mode': ref,
               'differences': ({m: metric_gain(metric_all[m], metric_all[ref]) for m in modes if m != ref}
                               if ref else {}),
               'paired_bootstrap_vs_reference': ({m: paired_bootstrap(rows, m, ref, metrics=('NDCG@1', 'NDCG@5', 'Hit@5'),
                                                                     seed=a.seed) for m in modes if m != ref}
                                                 if ref else {}),
               'parse_complete_rate': {m: sum(bool(r['rankings'][m].get('parse_complete')) for r in rows) / len(rows)
                                       for m in modes},
               'ranking_llm': ranker.stats(), 'config': config, 'run_dir': str(run_dir)}
    dump_json(run_dir / 'summary.json', summary)
    print('[RESULTS]', json.dumps({m: {k: round(v, 4) for k, v in (metric_all[m] or {}).items()
                                       if k in ('NDCG@1', 'NDCG@5', 'Hit@5')} for m in modes}, indent=2))
    print(f'Rankings: {path}\nSummary: {run_dir / "summary.json"}')


if __name__ == '__main__':
    main()
