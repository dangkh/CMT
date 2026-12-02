"""Books behaviour memory ("HOW ctx"): one Gemma call per 3-item window, used with the V1 behaviour Tree.

Books items carry little more than a title, and the next book is mostly decided by content (series, topic).
The prompt therefore shows the user's earlier history as reference and asks for
  WHAT  recommendation_behavior + semantic_focus: the concrete reading preference of the window;
  HOW   four comparison slots (history / topic / series / side) in trajectory_signature.
mechanism / scope / direction are DERIVED IN CODE from the slots (labels()), so the labels follow one fixed
rule set with a closed vocabulary and no "unknown". The record has the V1 fields (mechanism, scope, direction,
trajectory_signature) that bt4rec.cli.build_tree clusters and the ranking prompt shows.

Interface (as bt4rec.behavior.how_v2): configure(items, dataset, ctx), build_prompt(window) -> (prompt, None,
None), record_fields(window, response, None, None) -> dict.
"""
from __future__ import annotations

import json
import re

from bt4rec.behavior.parsing import enforce_structural_consistency, parse_json_response
from bt4rec.behavior.windows import make_prompt_summary

# Same name as the bt4rec experiments, so their caches are reused as they are.
VERSION_SUFFIX = "_books_ctx_v3c_ctx1"
DEFAULTS = {"max_seq_length": 4096, "max_new_tokens": 384}   # long histories: the prompt must not be truncated

CTX: dict = {}  # user_id -> [(absolute train position, item info)]


def configure(items, dataset, ctx) -> None:
    """ctx: user_id -> [(train position, item info)], the capped titled train history (windows.valid_history)."""
    CTX.clear()
    CTX.update({str(k): v for k, v in ctx.items()})


BODY = '''Produce TWO COMPLEMENTARY representations of the WINDOW.

A) RECOMMENDATION BEHAVIOR — semantic and discriminative
Describe the concrete reading preference shown by the WINDOW items (the earlier history
may confirm it). Preserve the evidence that is visible in titles/categories:
- genre/subgenre or topic/subject; fiction vs non-fiction; audience (children, YA, adult);
- series names / volume numbers; author when visible;
- style, mood, setting, era, region, or reading use case (textbook, guide, reference ...).
Be specific enough to separate relevant future books from unrelated ones.

B) TRAJECTORY SLOTS — fill each slot with exactly ONE allowed value. Never answer "unknown".
- history: is the WINDOW's main genre/topic already in the EARLIER HISTORY? Check every earlier item.
    same      = AT LEAST ONE earlier item has the same genre/topic
    related   = NO earlier item has it, but at least one earlier item has a neighbouring genre/topic
                (e.g. thriller vs mystery, baking vs cooking, fantasy vs science fiction)
    different = no earlier item has the same or a neighbouring genre/topic
    none      = the earlier history is empty
- topic: compare the WINDOW items with each other
    same      = all share one genre/topic (e.g. three thrillers, three cookbooks)
    related   = neighbouring genres/topics (e.g. thriller and mystery)
    different = at least one item has a clearly different genre/topic (e.g. romance and programming)
- series: same = at least two DIFFERENT window items name the SAME series (e.g. both contain
    "(Thomas & Friends)" or "Portal Chronicles"); otherwise none.
    Two items from two different series, same author, same genre or similar wording do NOT count.
- side: fiction | nonfiction | mixed   (of the window items)

STRICT RULES:
1. Describe the WINDOW; use the EARLIER HISTORY only for the history slot.
2. Do NOT predict or invent a future item.
3. trajectory_signature is EXACTLY the slot string below with one allowed value per slot,
   and no titles, names or topics.
4. recommendation_behavior and semantic_focus must keep concrete genre/topic/series names.
5. Return JSON only. No markdown.

Return exactly:
{
  "behavior_explanation": "1-2 sentences: what the window is about and how it relates to the earlier history",
  "recommendation_behavior": "one concise, concrete description of the reading preference in the window",
  "semantic_focus": ["3-8", "short", "semantic", "phrases"],
  "trajectory_signature": "history: <same|related|different|none>; topic: <same|related|different>; series: <same|none>; side: <fiction|nonfiction|mixed>",
  "confidence": 0.0
}
'''

SLOTS = {"history": ("same", "related", "different", "none"), "topic": ("same", "related", "different"),
         "series": ("same", "none"), "side": ("fiction", "nonfiction", "mixed")}


def slots(sig: str) -> dict:
    """Parse the slot string; raises ValueError when a slot is missing or not an allowed value."""
    out = {}
    for k, allowed in SLOTS.items():
        m = re.search(rf"{k}\s*[:=]\s*<?\s*([a-z\-]+)", sig.lower())
        v = m.group(1).replace("non-fiction", "nonfiction") if m else None
        if v == "non":
            v = "nonfiction"
        if v not in allowed:
            raise ValueError(f"slot {k}={v!r} not in {allowed}")
        out[k] = v
    return out


def signature(s: dict) -> str:
    return f"history: {s['history']}; topic: {s['topic']}; series: {s['series']}; side: {s['side']}"


def labels(s: dict, item_ids: list) -> tuple:
    """Slots -> (mechanism, scope, direction); first matching rule, closed vocabulary."""
    h, t = s["history"], s["topic"]
    if len(item_ids) != len(set(item_ids)):
        return "repetition", "same item", "repeat"
    if s["series"] == "same":
        return "collection expansion", "same collection/series", "stable"
    if h == "different":
        return ("shifting", "same subcategory", "shift") if t == "same" else \
               ("cross-category exploration", "cross-category", "shift")
    if t == "different":
        return "cross-category exploration", "mixed", "mixed"
    if h == "related":
        return ("adjacent exploration", "related category", "shift") if t == "same" else \
               ("broadening", "related category", "broaden")
    if t == "related":
        return "broadening", "related category", "broaden"
    return "persistence", "same subcategory", "stable"


def _history_block(w) -> str:
    prior = [info for p, info in CTX.get(str(w.user_id), []) if p < w.positions[0]]
    lines = "\n".join(f"{i}. {x.get('item_name', '')} | {x.get('item_category', '')}"
                      for i, x in enumerate(prior, 1)) or "None (the window holds the user's first choices)"
    return ("EARLIER HISTORY (reference only; the user's choices BEFORE the window, oldest -> newest).\n"
            "Do NOT describe these items. Use them only to judge how the window relates to the user's\n"
            "past (e.g. persistence of an earlier preference, returning to it, shifting away from it,\n"
            "expanding an earlier series):\n" + lines + "\n\nThe WINDOW below is what you describe.\n\n")


def build_prompt(w):
    head = "You are creating a behavioral memory from a SHORT OBSERVED reading/purchase window."
    rest = ("OBSERVED INTERACTIONS:\n" + json.dumps(make_prompt_summary(w), indent=2, ensure_ascii=False)
            + "\n\n" + BODY)
    return head + "\n\n" + _history_block(w) + rest, None, None


def record_fields(w, response: str, *_):
    """V1 behaviour record; a broken answer keeps a category-based fallback (parse_ok False)."""
    try:
        p = parse_json_response(response)
        rb = str(p.get("recommendation_behavior") or "").strip()
        ts = str(p.get("trajectory_signature") or "").strip()
        if not rb or not ts:
            raise ValueError("Missing recommendation_behavior / trajectory_signature")
        sf = p.get("semantic_focus") or []
        if not isinstance(sf, list):
            sf = [sf]
        sf = [str(x).strip() for x in sf if str(x).strip()][:8]
        s = slots(ts)
        ts = signature(s)
        m, sc, d, _, _ = enforce_structural_consistency(*labels(s, [str(x.get("item_id")) for x in w.items]), w.items)
        confidence = max(0., min(1., float(p.get("confidence") or 0.)))
        explanation = str(p.get("behavior_explanation") or "").strip()
        ok, error = True, None
    except Exception as ex:
        cat = list(dict.fromkeys(x.get("item_category", "Unknown") for x in w.items))
        rb = "Observed preference is concentrated around: " + ", ".join(cat[:4]) + "."
        ts = "uncertain observed behavior"
        explanation = f"User purchased {len(w.items)} observed items."
        sf, m, sc, d, confidence = cat[:8], "unknown", "unknown", "unknown", 0.0
        ok, error = False, repr(ex)
    return {"behavior_explanation": explanation, "recommendation_behavior": rb, "semantic_focus": sf,
            "trajectory_signature": ts, "behavior_signature": ts, "mechanism": m, "scope": sc, "direction": d,
            "confidence": confidence, "parse_ok": ok, "parse_error": error}
