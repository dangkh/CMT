"""CoMemTree with HOW v2: behavior states, collaborative state tree and candidate grounding (CPU only).

1. Behavior state. Each window's HOW v2 (``how_steps``) becomes a content-free vector: per aspect, whether
   its items continue an aspect of the latest / recent / earlier items or open it; the relation of opened
   aspects; items with no link. The vectors are clustered by K-means into K states.
2. Collaborative memory. A reverse suffix tree over each user's window-state sequence; a node stores the
   counts of the NEXT state. Prediction backs off from the deepest supported context:
        p <- (c_k + beta * p_parent) / (n_k + beta)      (nodes with fewer than min_support counts are skipped)
3. Grounding. Every state s keeps the profile p(f | s) of the code relation features f (``Features``) of the
   FIRST item of windows in state s (the item right after the previous window, like a test target), smoothed
   toward all positives; q(f) = the same features of sampled negatives. A candidate x is scored by
        log sum_s P(s | context) * L_s(x)  -  log L_q(x)          (L = product of Bernoulli rates)
   i.e. how likely x opens a window of the behavior that similar users show next, versus a random item.

Variants share the scorer and differ only in P(s | context):
   order k  the last k window states (the selected order is CoMemTree)
   order 0  the global next-state distribution (transfer without the user's state)
   latest   the user's own last state (no collaboration)
"""
from __future__ import annotations

import collections
import math
from typing import Dict, List, Sequence, Tuple

import numpy as np

BUCKETS = ('latest', 'recent', 'earlier')
RELS = ('complementary', 'adjacent', 'unrelated', 'new')


# ----------------------------------------------------------------------------- metrics (N@1, N@5, R@5)
def metrics(scores, ti: int) -> np.ndarray:
    """N@1, N@5, R@5 of the target index ``ti``; ties share the expected value."""
    scores = np.asarray(scores, float)
    s = scores[ti]
    gt = int((scores > s + 1e-9).sum())
    eq = int((np.abs(scores - s) <= 1e-9).sum())
    pos = range(gt + 1, gt + eq + 1)
    return np.array([sum(p == 1 for p in pos) / eq, sum(1 / math.log2(p + 1) for p in pos if p <= 5) / eq,
                     sum(p <= 5 for p in pos) / eq])


def boot(d, n: int = 2000, seed: int = 0) -> Tuple[float, float]:
    """Mean of paired differences and the one-sided bootstrap p = P(mean <= 0)."""
    d = np.asarray(d, float)
    idx = np.random.default_rng(seed).integers(0, len(d), size=(n, len(d)))
    return float(d.mean()), float((d[idx].mean(1) <= 0).mean())


def fmt_diff(A: np.ndarray, B: np.ndarray) -> str:
    return '  '.join(f'{n} {boot(A[:, j] - B[:, j])[0]:+.4f} (p={boot(A[:, j] - B[:, j])[1]:.3f})'
                     for j, n in enumerate(('N@1', 'N@5', 'R@5')))


# ----------------------------------------------------------------------------- item relation features
class Features:
    """Code relation features of ONE item to the numbered history (no LLM): per code aspect, whether it
    continues the latest / recent / earlier items, continues several items, opens the aspect; no link."""

    def __init__(self, H, kind: str):
        self.H, self.kind = H, kind
        self.aspects = [a for a, k in H.ASPECTS[kind].items() if k]
        self.names = [f'{a}:{b}' for a in self.aspects for b in BUCKETS] + [f'{a}:open' for a in self.aspects] \
            + [f'{a}:many' for a in self.aspects] + ['no_link']

    def steps(self, hist: Sequence[str], iid: str) -> dict:
        return self.H.item_steps(hist, iid, self.kind)

    def vec(self, st: dict) -> np.ndarray:
        x = dict.fromkeys(self.names, 0)
        for a, refs in st['continues'].items():
            if a in self.aspects:
                x[f'{a}:{self.H.gap_bucket(max(1, st["n"] - max(refs)))}'] = 1
                x[f'{a}:many'] = int(len(refs) >= 2)
        for a, _ in st['opens']:
            if a in self.aspects:
                x[f'{a}:open'] = 1
        x['no_link'] = int(not st['continues'])
        return np.array([x[k] for k in self.names], np.int8)


# ----------------------------------------------------------------------------- window state vector
def state_dims(H, kind: str) -> List[str]:
    asp = list(H.ASPECTS[kind])
    return ([f'{x}:{b}' for x in asp for b in BUCKETS] + [f'{x}:open' for x in asp]
            + [f'open:{r}' for r in RELS] + ['no_link'])


def state_vector(steps, H, names: Sequence[str]) -> np.ndarray:
    """Content-free HOW v2 vector of one window, averaged over its items."""
    ix = {n: i for i, n in enumerate(names)}
    v = np.zeros(len(names))
    steps = [s for s in steps or [] if isinstance(s, dict)]
    for st in steps:
        for e in st.get('continues') or []:
            k = f"{e.get('aspect')}:{H.gap_bucket(max(1, int(e.get('gap') or 1)))}"
            if k in ix:
                v[ix[k]] += 1
        for e in st.get('opens') or []:
            if f"{e.get('aspect')}:open" in ix:
                v[ix[f"{e.get('aspect')}:open"]] += 1
                v[ix[f"open:{e.get('relation') if e.get('relation') in RELS else 'new'}"]] += 1
        if not st.get('continues'):
            v[ix['no_link']] += 1
    return v / max(1, len(steps))


def state_text(cen_row: np.ndarray, names: Sequence[str]) -> str:
    """Readable, content-free description of a behavior state (used by the state-as-text ablation)."""
    def how(v):
        return 'usually' if v >= .6 else 'often' if v >= .35 else 'sometimes'
    parts = []
    for i in np.argsort(-cen_row):
        v = float(cen_row[i])
        if v < .2:
            break
        n = names[i]
        a, _, k = n.partition(':')
        if n == 'open:new':
            continue
        if n == 'no_link':
            t = 'picks items with no link to the history'
        elif a == 'open':
            t = {'complementary': 'adds complementary items', 'adjacent': 'moves to an adjacent area',
                 'unrelated': 'jumps to an unrelated area'}.get(k)
        elif k == 'latest':
            t = f'continues the {a} of the latest items'
        elif k == 'recent':
            t = f'continues the {a} of recent items'
        elif k == 'earlier':
            t = f'returns to the {a} of earlier items'
        elif k == 'open':
            t = f'opens a new {a}'
        else:
            t = None
        if t:
            parts.append(f'{how(min(v, 1.0))} {t}')
    return ('Over its next few items the user ' + ', '.join(parts[:5]) + '.') if parts else \
        'Over its next few items the user shows no clear pattern.'


# ----------------------------------------------------------------------------- K-means (deterministic)
def lse(a, axis=-1):
    m = np.max(a, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    return np.squeeze(m, axis) + np.log(np.sum(np.exp(a - m), axis=axis))


def sqd(X, C):
    """Squared distances without the N x K x D broadcast."""
    return np.maximum((X * X).sum(1)[:, None] - 2 * X @ C.T + (C * C).sum(1)[None], 0)


def kmeans(X, k: int, seed: int, iters: int = 60, n_init: int = 4):
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_init):
        c = X[[rng.integers(len(X))]]
        d = sqd(X, c)[:, 0]
        for _ in range(1, k):  # k-means++
            nxt = X[rng.choice(len(X), p=d / d.sum())] if d.sum() > 0 else X[rng.integers(len(X))]
            c = np.vstack([c, nxt])
            d = np.minimum(d, sqd(X, nxt[None])[:, 0])
        for _ in range(iters):
            lab = sqd(X, c).argmin(1)
            new = np.array([X[lab == j].mean(0) if (lab == j).any() else c[j] for j in range(k)])
            if np.allclose(new, c):
                break
            c = new
        inertia = sqd(X, c).min(1).sum()
        if best is None or inertia < best[0]:
            best = (inertia, c)
    return best[1]


def assign(X, c):
    return sqd(X, c).argmin(1)


# ----------------------------------------------------------------------------- collaborative state tree
class StateTree:
    """Reverse suffix tree over window states; node (context, most recent state first) -> next-state counts."""

    def __init__(self, K: int, max_order: int):
        self.K, self.O = K, max_order
        self.nodes: Dict[tuple, np.ndarray] = collections.defaultdict(lambda: np.zeros(K))

    def add(self, ctx: Sequence[int], nxt: int, w: float = 1.0) -> None:
        for k in range(0, min(self.O, len(ctx)) + 1):
            self.nodes[tuple(ctx[:k])][nxt] += w

    def dist(self, ctx: Sequence[int], order: int, beta: float, min_support: float):
        """Next-state distribution and the depth reached (0 = root = global distribution)."""
        root = self.nodes[()]
        p = (root + .5) / (root.sum() + .5 * self.K)
        depth = 0
        for k in range(1, min(order, len(ctx)) + 1):
            nd = self.nodes.get(tuple(ctx[:k]))
            if nd is None or nd.sum() < min_support:
                break
            p = (nd + beta * p) / (nd.sum() + beta)
            depth = k
        return p, depth


# ----------------------------------------------------------------------------- state profiles and scoring
def new_stats(K: int, F: int) -> dict:
    return {'pos': np.zeros((K, F)), 'cnt': np.zeros(K), 'gp': np.zeros(F), 'gn': np.zeros(F),
            'npos': 0.0, 'nneg': 0.0}


def background(stt: dict):
    pg = (stt['gp'] + 1) / (stt['npos'] + 2)
    q = np.clip((stt['gn'] + 1) / (stt['nneg'] + 2), 1e-4, 1 - 1e-4)
    return pg, q


def emissions(stt: dict, gamma: float):
    pg, _ = background(stt)
    p = np.clip((stt['pos'] + gamma * pg) / (stt['cnt'][:, None] + gamma), 1e-4, 1 - 1e-4)
    return np.log(p), np.log(1 - p)


def score(P, X, lp, l1p, q) -> np.ndarray:
    """log sum_s P(s) L_s(x) - log L_q(x) for every row x of X."""
    with np.errstate(divide='ignore'):
        lP = np.log(P)
    ll = X @ lp.T + (1 - X) @ l1p.T
    return lse(lP[None, :] + ll, 1) - (X @ np.log(q) + (1 - X) @ np.log(1 - q))
