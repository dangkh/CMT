"""CoMemTree with HOW v2: build the collaborative state tree and score every candidate (CPU only, no LLM).

Input : the HOW v2 behaviour memories of bt4rec.cli.precompute --behavior-domain how_v2
        (<how_v2_dir>/train_shared.jsonl and test_shared.jsonl), the frozen protocol and user_negatives.json.
Output: a score file for bt4rec.cli.run_v2 --cand-scores (default results/how_v2_scores_<dataset>.json):
          users[uid].cands        the 20 frozen candidates (same order as the candidate file)
          users[uid].tree         CoMemTree score (selected K / order / smoothing)
          users[uid].tree0        order 0 = global next-state distribution (transfer, no user state)
          users[uid].tree1..      order k
          users[uid].latest       next state := the user's own last state (no collaboration)
          users[uid].heur         content-only control (continued aspects weighted by recency)
          users[uid].pred_states  top-3 predicted next states [state, probability]; states[] has their text
Model : see bt4rec.tree.comemtree_v2. K, order, beta, min_support and gamma are chosen on validation users
        (20% of the users, their LAST train transition); the test items are never used for selection.
        The tree is built from the train windows of all users; every eval user is scored with its OWN
        transitions removed (leave-self-out), so the gain comes from the other users.

    python -m bt4rec.cli.score_tree_v2 --dataset Video_Games
"""
from __future__ import annotations

import argparse
import collections
import json
import random
from pathlib import Path

import numpy as np

from bt4rec.tree import comemtree_v2 as C


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--data-root', default='data')
    ap.add_argument('--pre', default=None,
                    help='HOW v2 memories folder (default: how_v2_dir of configs/datasets/<dataset>.yaml)')
    ap.add_argument('--history-size', type=int, default=None, help='default: history_size of the dataset config')
    ap.add_argument('--max-order', type=int, default=3)
    ap.add_argument('--ks', default='10,20,30,50', help='numbers of states tried on the validation users')
    ap.add_argument('--max-train-users', type=int, default=0, help='0 = all users in train_shared.jsonl')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--exclude-eval-users', action='store_true',
                    help="drop the eval users' train windows from the tree (default: keep them; each eval user is "
                         "then scored with its own transitions removed = leave-self-out)")
    ap.add_argument('--save-scores', default=None, help='default results/how_v2_scores_<dataset>.json')
    return ap.parse_args(argv)


def main(argv=None) -> None:
    a = parse_args(argv)
    from bt4rec.behavior import how_v2 as H
    from bt4rec.common.io import load_user_ids_file
    from bt4rec.config import load_dataset_config
    from bt4rec.data.candidates import get_candidates_for_user, load_candidate_file
    from bt4rec.data.protocol import negative_ids

    cfg = load_dataset_config(a.dataset)
    ds = cfg['dataset']
    pre = a.pre or cfg.get('how_v2_dir') or f'precomputed/{ds}_how_v2'
    hs = a.history_size or int(cfg.get('history_size', 20))
    load = lambda p: {str(k): v for k, v in json.load(open(p, encoding='utf-8')).items()}  # noqa: E731
    items = load(f'{a.data_root}/{ds}/items.json')
    seqs = load(f'{a.data_root}/{ds}/user_sequences.json')
    negs = load(f'{a.data_root}/{ds}/user_negatives.json')
    H.configure(items, ds, {})
    kind = H.kind_of(ds)
    F = C.Features(H, kind)
    rng = random.Random(a.seed)
    pool = sorted({str(x) for u, e in negs.items() if u in seqs for x in negative_ids(e, u) if str(x) in items})
    if kind == 'book' and H._CTX.get('tags'):
        # Books facts beyond series / format come from title tags; untagged random negatives would look
        # "fact-less" and make every fact look like a sign of a true next item.
        tagged = set(H._CTX['tags'])
        pool = [x for x in pool if x in tagged] or sorted(tagged)
        print(f'   Books: negatives drawn from the {len(pool)} tagged items only', flush=True)
    eval_set = {str(u) for u in load_user_ids_file(cfg['eval_users'])}
    names = C.state_dims(H, kind)

    # ---- training windows
    wins = collections.defaultdict(list)
    n_bad = 0
    for line in open(f'{pre}/train_shared.jsonl', encoding='utf-8'):
        r = json.loads(line)
        u = str(r.get('user_id'))
        if a.exclude_eval_users and u in eval_set:
            continue
        steps = H.steps_of(r)
        if not steps:
            n_bad += 1
            continue
        ids = [str(x.get('item_id')) for x in r.get('interaction_sequence') or []]
        wins[u].append((int(r.get('window_index', 0)), ids, C.state_vector(steps, H, names)))
    if not wins:
        raise ValueError(f'{pre}/train_shared.jsonl has no HOW v2 windows (precompute --behavior-domain how_v2)')
    users = sorted(u for u in wins if len(wins[u]) >= 2 and u in seqs)
    rng.shuffle(users)
    if a.max_train_users:
        users = users[:a.max_train_users]
    n_val = max(1, len(users) // 5)
    val_users, tr_users = set(users[:n_val]), set(users[n_val:])

    def locate(train, ids):
        for i in range(len(train) - len(ids), -1, -1):
            if train[i:i + len(ids)] == ids:
                return i
        return None

    U = {}  # user -> {'S': window state vectors, 'ex': {window j: (x of its first item, x of 19 negatives)}}
    n_loc = n_tr = 0
    for u in users:
        W = sorted(wins[u], key=lambda w: w[0])
        train = [str(x) for x in seqs[u].get('train') or []]
        seen = set(train)
        ex = {}
        for j in range(1, len(W)):
            n_tr += 1
            t = locate(train, W[j][1])
            if t is None or t == 0:
                continue
            neg = []
            for _ in range(500):
                if len(neg) >= 19:
                    break
                x = rng.choice(pool)
                if x not in seen and x not in neg:
                    neg.append(x)
            if len(neg) < 19:
                continue
            hist = train[max(0, t - hs):t]
            ex[j] = (F.vec(F.steps(hist, train[t])), np.array([F.vec(F.steps(hist, c)) for c in neg]))
            n_loc += 1
        U[u] = {'S': np.array([w[2] for w in W]), 'ex': ex}
    print(f'##### {ds}: {len(tr_users)} tree users + {len(val_users)} validation users, '
          f'{sum(len(U[u]["S"]) for u in users)} windows ({n_bad} without HOW v2 steps), '
          f'{n_tr} transitions, {n_loc} with a located first item | state dims {len(names)}, '
          f'item features {len(F.names)}', flush=True)

    # ---- eval users: candidates, features, window states
    test = {}
    for line in open(f'{pre}/test_shared.jsonl', encoding='utf-8'):
        r = json.loads(line)
        test[str(r['user_id'])] = r
    frozen = load_candidate_file(cfg['candidate_file'])
    E = []
    for u in sorted(eval_set):
        if u not in test or u not in seqs:
            continue
        cands, targets = get_candidates_for_user(u, seqs[u], {}, frozen, a.seed)
        cands = [str(c) for c in cands]
        if not targets or str(targets[0]) not in cands:
            continue
        hist = [str(x) for x in seqs[u].get('train', [])][-hs:]
        st = [F.steps(hist, c) for c in cands]
        S = np.array([C.state_vector(H.steps_of(b), H, names) for b in
                      sorted(test[u].get('generated_behaviors') or [], key=lambda b: b.get('window_index', 0))])
        if len(S) == 0:
            continue
        E.append({'u': u, 'ti': cands.index(str(targets[0])), 'cands': cands, 'S': S,
                  'X': np.array([F.vec(s) for s in st]), 'heur': np.array(H.continuation_scores(st))})
    print(f'   eval users with windows: {len(E)}', flush=True)

    def ctx_of(lab, j):
        """States before window j, most recent first."""
        return [int(s) for s in reversed(lab[max(0, j - a.max_order):j])]

    def contribute(u, L, tree, stt, w):
        for j in range(1, len(L)):
            tree.add(ctx_of(L, j), int(L[j]), w)
            if j in U[u]['ex']:
                xp, xn = U[u]['ex'][j]
                stt['pos'][L[j]] += w * xp
                stt['cnt'][L[j]] += w
                stt['gp'] += w * xp
                stt['npos'] += w
                stt['gn'] += w * xn.sum(0)
                stt['nneg'] += w * len(xn)

    def build(K, user_set):
        allX = np.vstack([U[u]['S'] for u in sorted(tr_users)])  # sorted: set order changes per process
        cen = C.kmeans(allX, K, a.seed)
        lab = {u: C.assign(U[u]['S'], cen) for u in users}
        tree = C.StateTree(K, a.max_order)
        stt = C.new_stats(K, len(F.names))
        for u in sorted(user_set):
            contribute(u, lab[u], tree, stt, 1.0)
        return cen, lab, tree, stt

    # ---- choose K / order / smoothing on the validation users' LAST transition
    grid_t = [(o, b, m) for o in range(a.max_order + 1) for b in (2, 10, 50) for m in (5, 20, 50)]
    gammas = (5, 20, 100)
    results = {}
    for K in [int(k) for k in a.ks.split(',')]:
        cen, lab, tree, stt = build(K, tr_users)
        _, q = C.background(stt)
        V = []
        for u in sorted(val_users):
            L = lab[u]
            j = len(L) - 1
            if j in U[u]['ex']:
                xp, xn = U[u]['ex'][j]
                V.append((ctx_of(L, j), int(L[j]), np.vstack([xp[None], xn])))
        for g in gammas:
            lp, l1p = C.emissions(stt, g)
            for o, b, m in grid_t:
                r = [C.metrics(C.score(tree.dist(c, o, b, m)[0], X, lp, l1p, q), 0) for c, _, X in V]
                results[(K, o, b, m, g)] = float(np.mean([x[:2].mean() for x in r]))
        acc = []
        for o in range(a.max_order + 1):
            rk = [int((tree.dist(c, o, 10, 20)[0] > tree.dist(c, o, 10, 20)[0][s]).sum()) for c, s, _ in V]
            acc.append(f'{o}:{np.mean([x == 0 for x in rk]):.3f}/{np.mean([x < 3 for x in rk]):.3f}')
        stay = np.mean([bool(c) and c[0] == s for c, s, _ in V])
        print(f'   K={K}: val users {len(V)}; best per order ' + ', '.join(
            f'{o}:{max(v for kk, v in results.items() if kk[0] == K and kk[1] == o):.4f}'
            for o in range(a.max_order + 1)) + ' | next-state acc@1/@3 ' + ', '.join(acc)
            + f', latest(stay):{stay:.3f}', flush=True)
    best = max(results, key=results.get)
    K = best[0]
    best_by_order = {o: max((g for g in results if g[0] == K and g[1] == o), key=results.get)
                     for o in range(a.max_order + 1)}
    print(f'   chosen (K, order, beta, min_support, gamma) = {best}  val {results[best]:.4f}', flush=True)

    # ---- final tree on all training users; every eval user is scored without its own transitions
    cen, lab, tree, stt = build(K, tr_users | val_users)
    Sc = {'cont_heur': [], 'latest (stay)': []}
    Sc.update({f'order {o}': [] for o in range(a.max_order + 1)})
    Sc['CoMemTree'] = []
    pred, pred0, last, depth, n_self = [], [], [], collections.Counter(), 0

    def scores_for(e, ctx):
        _, q = C.background(stt)
        out = {}
        lp, l1p = C.emissions(stt, best[4])
        one = np.zeros(K)
        one[ctx[0]] = 1
        out['latest (stay)'] = C.score(one, e['X'], lp, l1p, q)
        for o in range(a.max_order + 1):
            g = best_by_order[o]
            lpo, l1po = C.emissions(stt, g[4])
            out[f'order {o}'] = C.score(tree.dist(ctx, *g[1:4])[0], e['X'], lpo, l1po, q)
        P, d = tree.dist(ctx, *best[1:4])
        out['CoMemTree'] = C.score(P, e['X'], lp, l1p, q)
        return out, P, d

    for e in E:
        L = C.assign(e['S'], cen)
        ctx = [int(s) for s in reversed(L[-a.max_order:])]
        Sc['cont_heur'].append(e['heur'])
        own = e['u'] in lab and e['u'] in (tr_users | val_users)
        if own:  # leave-self-out
            n_self += 1
            contribute(e['u'], lab[e['u']], tree, stt, -1.0)
        out, P, d = scores_for(e, ctx)
        P0 = tree.dist(ctx, *best_by_order[0][1:4])[0]
        if own:
            contribute(e['u'], lab[e['u']], tree, stt, 1.0)
        for k, v in out.items():
            Sc[k].append(v)
        depth[d] += 1
        pred.append([[int(s), round(float(P[s]), 4)] for s in np.argsort(-P)[:3]])
        pred0.append([[int(s), round(float(P0[s]), 4)] for s in np.argsort(-P0)[:3]])
        last.append(int(ctx[0]))
    print(f'   leave-self-out applied to {n_self}/{len(E)} eval users', flush=True)
    M = {k: np.array([C.metrics(s, E[i]['ti']) for i, s in enumerate(v)]) for k, v in Sc.items()}
    print(f'   scorer alone on {len(E)} eval users:   N@1    N@5    R@5   | depth reached {dict(sorted(depth.items()))}')
    for k, m in M.items():
        print(f'     {k:24s} ' + ' '.join(f'{x:.3f}' for x in m.mean(0)))
    print(f'     order 0 - cont_heur (transfer):     {C.fmt_diff(M["order 0"], M["cont_heur"])}')
    for o in range(1, a.max_order + 1):
        print(f'     order {o} - order 0 (transition):   {C.fmt_diff(M[f"order {o}"], M["order 0"])}')
    print(f'     CoMemTree - latest (stay):          {C.fmt_diff(M["CoMemTree"], M["latest (stay)"])}')

    sizes = collections.Counter(int(s) for u in users for s in lab[u])
    states = []
    for s in range(K):
        top = [(names[i], round(float(cen[s][i]), 2)) for i in np.argsort(-cen[s]) if cen[s][i] >= .2][:5]
        states.append({'id': s, 'size': sizes[s], 'top': top, 'text': C.state_text(cen[s], names)})
    tot = sum(sizes.values()) or 1
    print('   states (share of training windows; centroid features >= .2):')
    for st in sorted(states, key=lambda x: -x['size']):
        print(f"     s{st['id']:<3d} {st['size'] / tot:5.1%}  " + ', '.join(f'{n} {v}' for n, v in st['top']))
    out = Path(a.save_scores or f'results/how_v2_scores_{ds}.json')
    out.parent.mkdir(parents=True, exist_ok=True)
    r5 = lambda v: [round(float(x), 5) for x in v]  # noqa: E731
    with out.open('w', encoding='utf-8') as f:
        json.dump({'dataset': ds, 'variant': 'comemtree_how_v2', 'pre': pre,
                   'chosen': {'K': best[0], 'order': best[1], 'beta': best[2], 'min_support': best[3],
                              'gamma': best[4]},
                   'state_dims': names, 'states': states,
                   'users': {e['u']: {'cands': e['cands'], 'tree': r5(Sc['CoMemTree'][i]), 'heur': r5(e['heur']),
                                      'latest': r5(Sc['latest (stay)'][i]),
                                      'pred_states': pred[i], 'pred_states0': pred0[i], 'last_state': last[i],
                                      **{f'tree{o}': r5(Sc[f'order {o}'][i]) for o in range(a.max_order + 1)}}
                             for i, e in enumerate(E)}}, f)
    print(f'   saved -> {out}', flush=True)


if __name__ == '__main__':
    main()
