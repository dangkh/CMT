"""HOW v2: window HOW as the continuation of the user's earlier choices (precompute --behavior-domain how_v2).

HOW of a window = how each of its (3) items relates to the user's EARLIER choices: which aspects
(series, creator, platform, genre, ...) it continues from which earlier items, and which new aspect it opens.
  * Windows are the same non-overlapping 3-item train windows as HOW v1 (one Gemma call per window); the
    prompt describes ONLY the window but sees the preceding (capped) train history as reference, so a
    return to an old interest is visible inside the window's own HOW.
  * Aspects that item metadata gives are detected by CODE (bt4rec.guidance.attrs) and given to Gemma as
    facts; Gemma adds only what metadata misses and the relation of a newly opened aspect.
  * Two views are stored per window:
      how_steps             personal: per item, the continued aspects with the referenced item ids and the
                            gap, and the opened aspects with their relation (rendered for the ranker with the
                            user's own history numbers and titles)
      trajectory_signature  content-free canonical string, e.g.
                            "continues platform (recent), series (earlier); opens item type (complementary)"
                            + mechanism / scope / direction on the HOW v1 taxonomy.
No held-out item is ever read: windows come from TRAIN history only.
Older caches name the personal view ``thread_steps``; ``steps_of`` reads both.
The window prompt and the ranker-side wording ("continues the genre thread of #3 ...") are kept verbatim
from the experiments, so cached memories and reported results stay reproducible.
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from bt4rec.guidance.attrs import describe_book, describe_item

RELATIONS = ("complementary", "adjacent", "unrelated")
BUCKETS = ("latest", "recent", "earlier")

# aspect -> describe_item key (code-detected); aspects without a key are LLM-only.
ASPECTS = {
    "video": {"platform": "pf", "series": "fr", "creator": "cr", "genre": "gr", "item type": "ty", "use": None},
    "music": {"creator": "cr", "genre": "gn", "style": "sg", "era": None, "edition": None},
    "generic": {"creator": "cr", "series": "fr", "genre": "gn", "topic": None, "audience": None},
    # Books: title only (fair to the baselines); series by code from the title, author / genre / audience from the
    # cached Gemma title tags (data/<DS>/item_tags.json), format by code from title words
    "book": {"creator": "cr", "series": "fr", "genre": "gn", "subgenre": "sg", "topic": "tp", "audience": "au",
             "format": "fm"},
}
SCOPE_OF = {"series": "same collection/series", "creator": "same creator", "genre": "same subcategory",
            "style": "same subcategory", "topic": "same subcategory"}
MAX_CONT, MAX_OPEN, MAX_REFS = 3, 2, 3

_CTX: Dict[str, Any] = {"items": None, "kind": "generic", "prior": {}, "desc": {}, "tags": {}}


def kind_of(dataset: str) -> str:
    d = (dataset or "").lower()
    if "book" in d:
        return "book"
    return "video" if "video" in d else "music" if d.startswith("cd") or "music" in d else "generic"


def configure(items: Dict[str, Any], dataset: str, valid_by_user: Dict[str, List[Tuple[int, dict]]]) -> None:
    """valid_by_user: the (position, window-item) list each user's windows were cut from."""
    kind = kind_of(dataset)
    tags = {}
    if kind == "book":
        import os
        path = os.environ.get("BT4REC_ITEM_TAGS") or f"data/{dataset}/item_tags.json"
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                tags = {str(k): v for k, v in json.load(f).items()}
            # topics present on too many items link unrelated books (e.g. "vampires" is fine, "family" is not)
            from bt4rec.guidance.attrs import BOOK_TOPIC_MAX_SHARE, _norm_name
            df: Dict[str, int] = {}
            for t in tags.values():
                for x in {_norm_name(v) for v in (t.get("topics") or [])}:
                    if x:
                        df[x] = df.get(x, 0) + 1
            common = frozenset(x for x, c in df.items() if c > BOOK_TOPIC_MAX_SHARE * max(1, len(tags)) and c >= 5)
            for t in tags.values():
                t["_common_topics"] = common
        else:
            print(f"[how_v2] WARNING: {path} not found: Books facts = title series/format only "
                  "(optional title tags)", flush=True)
    _CTX.update(items=items, kind=kind, prior=valid_by_user, desc={}, tags=tags)


def _desc(iid: str) -> Dict[str, Optional[str]]:
    d = _CTX["desc"]
    if iid not in d:
        info = (_CTX["items"] or {}).get(str(iid), {}) or {}
        d[iid] = (describe_book(info, _CTX["tags"].get(str(iid))) if _CTX["kind"] == "book"
                  else describe_item(info, _CTX["kind"] == "video"))
    return d[iid]


def gap_bucket(gap: int) -> str:
    return "latest" if gap <= 1 else "recent" if gap <= 3 else "earlier"


def _value(desc: Dict[str, Optional[str]], key: str, kind: str) -> Optional[str]:
    v = (desc.get(key) or "").strip().lower() or None
    if kind == "video" and key == "ty" and v == "game":
        return None  # game after games is trivial; only non-game item types are informative
    if kind == "video" and key == "fr" and (desc.get("ty") or "game") != "game":
        return None  # an accessory's title head ("xbox one ...") is not a series
    return v


def _values(desc: Dict[str, Optional[str]], key: str, kind: str) -> frozenset:
    """Set of values of one aspect; '|' separates several values (Books topics). One value = old behaviour."""
    v = _value(desc, key, kind)
    return frozenset(x.strip() for x in v.split("|") if x.strip()) if v else frozenset()


def code_facts(descs: Sequence[Dict[str, Optional[str]]], first_step: int, kind: str) -> Dict[int, Dict[str, Any]]:
    """descs[0..] = prior history + window (1-based numbers); facts for numbers >= first_step.
    An item continues an aspect when it shares at least one value of it with an earlier item."""
    aspects = ASPECTS[kind]
    out: Dict[int, Dict[str, Any]] = {}
    for n in range(first_step, len(descs) + 1):
        cont, opens = {}, []
        for a, key in aspects.items():
            if not key:
                continue
            v = _values(descs[n - 1], key, kind)
            if not v:
                continue
            refs = [k for k in range(1, n) if _values(descs[k - 1], key, kind) & v]
            if refs:
                cont[a] = refs[-MAX_REFS:]
            elif any(_values(descs[k - 1], key, kind) for k in range(1, n)) or (key == "ty" and kind == "video"):
                opens.append(a)
        out[n] = {"continues": cont, "opens": opens}
    return out


def _facts_text(facts: Dict[int, Dict[str, Any]]) -> str:
    lines = []
    for n, f in facts.items():
        parts = [f"continues {a} of " + ", ".join(f"#{k}" for k in refs) for a, refs in f["continues"].items()]
        parts += [f"new {a} (first time)" for a in f["opens"]]
        lines.append(f"- #{n}: " + ("; ".join(parts) if parts else "nothing detected from metadata"))
    return "\n".join(lines)


def _line(n: int, x: dict) -> str:
    return f"{n}. {x.get('item_name') or x.get('item', '')} | {x.get('item_category') or x.get('category', '')}"


def steps_of(behavior: Optional[dict]) -> Optional[List[dict]]:
    """Personal HOW v2 view of one cached window (``how_steps``; ``thread_steps`` in older caches)."""
    b = behavior or {}
    return b.get("how_steps", b.get("thread_steps"))


def window_context(user_id: str, positions: Sequence[int]) -> List[dict]:
    return [info for p, info in _CTX["prior"].get(str(user_id), []) if p < positions[0]]


def build_prompt_parts(prior: Sequence[dict], window: Sequence[dict], kind: str,
                       with_what: bool = True) -> Tuple[str, Dict[int, Dict[str, Any]]]:
    """Window prompt (the text is kept verbatim from the experiments so cached windows stay valid);
    with_what=False: HOW only, shorter answer."""
    descs = [_desc(x["item_id"]) for x in list(prior) + list(window)]
    first = len(prior) + 1
    facts = code_facts(descs, first, kind)
    names = list(ASPECTS[kind])
    llm_only = [a for a, k in ASPECTS[kind].items() if not k]
    hist = "\n".join(_line(i, x) for i, x in enumerate(prior, 1)) or "None (these are the user's first choices)"
    win = "\n".join(_line(i, x) for i, x in enumerate(window, first))
    nums = ", ".join(f"#{n}" for n in range(first, first + len(window)))
    views = ("Produce TWO views.\nA) WHAT: one concise, concrete description of the preference shown by the "
             "WINDOW items\n   (content words allowed here), plus 3-8 short semantic phrases.\nB) " if with_what
             else "Describe ONLY the ")
    what_json = '"recommendation_behavior": "...", "semantic_focus": ["..."],\n ' if with_what else ""
    prompt = f"""You are creating a behavioral memory from a user's LATEST choices.

Earlier history (reference only, do NOT describe it):
{hist}

Window to describe (the latest {len(window)} choices, oldest -> newest):
{win}

Facts detected from item metadata (trust them; do not contradict them):
{_facts_text(facts)}

{views}HOW as THREAD CONTINUATION. A thread is an aspect shared by items: {", ".join(names)}.
   One item can continue several threads and can also open a new aspect.
   For EACH of {nums}: which earlier items (any smaller number, including earlier window items) it
   continues and on which aspect, and which new aspect it opens with its relation to earlier items
   ({" | ".join(RELATIONS)}). The facts above are already counted: add only what they miss
   (especially {", ".join(llm_only)}), and give the relation of every "new ... (first time)" fact.
   In B refer to items ONLY by number. Never write titles, names, genres, platforms or other content words.

Return ONE compact JSON object only (no markdown, no indentation, keep every field short):
{{{what_json}"steps": [{{"item": {first}, "continues": [{{"aspect": "...", "history_items": [numbers]}}],
            "opens": [{{"aspect": "...", "relation": "...", "history_items": [numbers]}}]}}],
 "confidence": 0.0}}"""
    return prompt, facts


def build_prompt(w) -> Tuple[str, Dict[int, Dict[str, Any]], int]:
    prior = window_context(w.user_id, w.positions)
    prompt, facts = build_prompt_parts(prior, w.items, _CTX["kind"])
    return prompt, facts, len(prior)


def _aspect(x: Any, names: Sequence[str]) -> Optional[str]:
    a = str(x or "").strip().lower().replace("_", " ")
    a = {"franchise": "series", "brand": "creator", "artist": "creator", "author": "creator", "developer": "creator",
         "publisher": "creator", "type": "item type", "subgenre": "style", "sub-genre": "style",
         "format": "edition", "context": "use"}.get(a, a)
    return a if a in names else None


def merge_steps(parsed: Optional[dict], facts: Dict[int, Dict[str, Any]], kind: str) -> Dict[int, Dict[str, Any]]:
    """Code facts are authoritative for code aspects; the LLM adds LLM-only aspects and open relations."""
    names = list(ASPECTS[kind])
    code_aspects = {a for a, k in ASPECTS[kind].items() if k}
    llm = {}
    for s in (parsed or {}).get("steps") or []:
        try:
            llm[int(s.get("item"))] = s
        except (TypeError, ValueError, AttributeError):
            continue
    out = {}
    for n, f in facts.items():
        s = llm.get(n) or {}
        cont = {a: list(r) for a, r in f["continues"].items()}
        for e in s.get("continues") or []:
            if not isinstance(e, dict):
                continue
            a = _aspect(e.get("aspect"), names)
            raw = e.get("history_items") if isinstance(e.get("history_items"), list) else []
            nums = [int(str(k).strip().lstrip("#")) for k in raw if str(k).strip().lstrip("#").isdigit()]
            refs = sorted({k for k in nums if 1 <= k < n})
            if a and refs and a not in code_aspects and a not in cont:
                cont[a] = refs[-MAX_REFS:]
        rel = {}
        llm_opens = []
        for e in s.get("opens") or []:
            if not isinstance(e, dict):
                continue
            a = _aspect(e.get("aspect"), names)
            r = str(e.get("relation") or "").strip().lower()
            r = r if r in RELATIONS else "new"
            if a:
                rel.setdefault(a, r)
                if a not in code_aspects:
                    llm_opens.append(a)
        opens = [(a, rel.get(a, "new")) for a in f["opens"]]
        opens += [(a, rel[a]) for a in dict.fromkeys(llm_opens) if a not in cont and a not in dict(opens)]
        out[n] = {"continues": dict(list(cont.items())[:MAX_CONT]), "opens": opens[:MAX_OPEN]}
    return out


def signature(steps: Dict[int, Dict[str, Any]], kind: str) -> Tuple[str, Dict[str, str], Dict[str, str]]:
    """Window-level, content-free. A continued aspect keeps the bucket of the FIRST window item that
    continues it (how the window entered that thread: a return to an old interest stays 'earlier')."""
    order = list(ASPECTS[kind])
    cont: Dict[str, str] = {}
    opens: Dict[str, str] = {}
    for n in sorted(steps):
        for a, refs in steps[n]["continues"].items():
            cont.setdefault(a, gap_bucket(n - max(refs)))
        for a, r in steps[n]["opens"]:
            if a not in cont:
                opens.setdefault(a, r)
    cont = {a: cont[a] for a in order if a in cont}
    opens = {a: opens[a] for a in order if a in opens and a not in cont}
    c = ", ".join(f"{a} ({b})" for a, b in list(cont.items())[:MAX_CONT]) or "no earlier thread"
    o = ", ".join(f"{a} ({r})" for a, r in list(opens.items())[:MAX_OPEN]) or "nothing new"
    return f"continues {c}; opens {o}", cont, opens


def labels(cont: Dict[str, str], opens: Dict[str, str]) -> Tuple[str, str, str]:
    """Map a signature onto the existing mechanism / scope / direction taxonomy (Tree constraint buckets)."""
    rel = set(opens.values())
    if not cont:
        if rel & {"complementary", "adjacent"}:
            return "adjacent exploration", "related category", "shift"
        return "cross-category exploration", "cross-category", "shift"
    scope = next((SCOPE_OF[a] for a in cont if a in SCOPE_OF), "same broad category")
    if "series" in cont:
        return "collection expansion", "same collection/series", "return" if cont["series"] == "earlier" else "stable"
    if "earlier" in cont.values() and "latest" not in cont.values():
        return "returning", scope, "return"
    if opens:
        return "broadening", scope, "broaden"
    return "persistence", scope, "stable"


def parse_json(text: str) -> dict:
    t = text.strip()
    t = re.sub(r"^```(?:json)?|```$", "", t, flags=re.M).strip()
    i, j = t.find("{"), t.rfind("}")
    if i < 0 or j <= i:
        raise ValueError("no JSON object")
    return json.loads(t[i:j + 1])


def _salvage_steps(response: str) -> Optional[dict]:
    """Complete step objects of a truncated "steps" array (each {"item": n, ...} that closes)."""
    i = (response or "").find('"steps"')
    if i < 0:
        return None
    steps, depth, start = [], 0, None
    text = response[i:]
    j = text.find("[")
    for k, ch in enumerate(text[j + 1:] if j >= 0 else "", j + 1):
        if ch == "{":
            depth += 1
            start = k if depth == 1 else start
        elif ch == "}":
            depth -= 1
            if depth == 0 and start is not None:
                try:
                    steps.append(json.loads(text[start:k + 1]))
                except json.JSONDecodeError:
                    pass
        elif ch == "]" and depth == 0:
            break
    return {"steps": steps} if steps else None


def record_fields(w, response: str, facts: Dict[int, Dict[str, Any]], n_prior: int) -> Dict[str, Any]:
    """Cache fields for one window. A parse failure keeps the code facts (HOW stays valid)."""
    kind = _CTX["kind"]
    try:
        p = parse_json(response)
        rb = str(p.get("recommendation_behavior") or "").strip()
        if not rb:
            raise ValueError("missing recommendation_behavior")
        sf = p.get("semantic_focus") or []
        sf = [str(x).strip() for x in (sf if isinstance(sf, list) else [sf]) if str(x).strip()][:8]
        conf = max(0.0, min(1.0, float(p.get("confidence") or 0.0)))
        ok, err = True, None
    except Exception as ex:  # noqa: BLE001
        p, ok, err, conf = None, False, repr(ex), 0.0
        # Truncated / malformed JSON: salvage WHAT from the text before falling back to categories.
        m = re.search(r'"recommendation_behavior"\s*:\s*"((?:[^"\\]|\\.)+)"', response or "")
        cat = list(dict.fromkeys(x.get("item_category", "Unknown") for x in w.items))
        rb = json.loads('"' + m.group(1) + '"').strip() if m else "Observed preference is concentrated around: " + ", ".join(cat[:4]) + "."
        sm = re.search(r'"semantic_focus"\s*:\s*\[([^\]]*)\]', response or "")
        sf = [x.strip() for x in re.findall(r'"([^"]+)"', sm.group(1))][:8] if sm else cat[:8]
        p = _salvage_steps(response)
    steps = merge_steps(p, facts, kind)
    sig, cont, opens = signature(steps, kind)
    m, s, d = labels(cont, opens)
    ids = [x["item_id"] for x in window_context(w.user_id, w.positions)] + [x["item_id"] for x in w.items]
    how_steps_ = [{"item_id": ids[n - 1],
                     "continues": [{"aspect": a, "ref_ids": [ids[k - 1] for k in refs], "gap": n - max(refs)}
                                   for a, refs in st["continues"].items()],
                     "opens": [{"aspect": a, "relation": r} for a, r in st["opens"]]}
                    for n, st in sorted(steps.items())]
    return {"recommendation_behavior": rb, "semantic_focus": sf, "trajectory_signature": sig,
            "behavior_signature": sig, "mechanism": m, "scope": s, "direction": d, "confidence": conf,
            "behavior_explanation": sig, "how_steps": how_steps_, "how_prior_items": n_prior,
            "parse_ok": ok, "parse_error": err, "parse_salvaged": (not ok) and p is not None}


# ----------------------------------------------------------------------------- ranker side
def _refs_text(ids: Sequence[str], hist_ids: Sequence[str], titles: Sequence[str]) -> str:
    pos = {iid: i for i, iid in enumerate(hist_ids, 1)}  # last occurrence wins
    out = [f'#{pos[i]} "{titles[pos[i] - 1]}"' for i in ids if i in pos]
    return ", ".join(out)


def render_personal(how_steps: Optional[List[dict]], hist_ids: Sequence[str], titles: Sequence[str]) -> Dict[str, Any]:
    """HOW v2 of the user's OWN latest window, with the ranker's history numbers and titles."""
    pos = {iid: i for i, iid in enumerate(hist_ids, 1)}
    lines = []
    for st in how_steps or []:
        me = pos.get(st.get("item_id"))
        if not me:
            continue
        parts = []
        for e in st.get("continues") or []:
            r = _refs_text(e.get("ref_ids") or [], hist_ids, titles)
            if r:
                parts.append(f"continues the {e['aspect']} thread of {r} ({gap_bucket(int(e.get('gap') or 1))})")
        parts += [f"opens a new {e['aspect']} ({e.get('relation', 'new')})" for e in st.get("opens") or []]
        lines.append(f'#{me} "{titles[me - 1]}": ' + ("; ".join(parts) if parts else "no link to earlier items"))
    return {"latest_choices": lines or ["not available"]}


# ----------------------------------------------------------------------------- candidate side (code only)
RECENCY_WEIGHT = {"latest": 1.0, "recent": 0.7, "earlier": 0.4}


def item_steps(hist_ids: Sequence[str], iid: str, kind: str) -> Dict[str, Any]:
    """Code-only HOW v2 relation of ONE item (candidate or target) to the numbered history."""
    descs = [_desc(h) for h in hist_ids] + [_desc(iid)]
    n = len(descs)
    st = merge_steps(None, code_facts(descs, n, kind), kind)[n]
    return {**st, "n": n}


def continuation_scores(steps: Sequence[Dict[str, Any]]) -> List[float]:
    """Content-only control (no collaboration): continued aspects weighted by recency."""
    return [sum(RECENCY_WEIGHT[gap_bucket(max(1, s["n"] - max(r)))] for r in s["continues"].values())
            for s in steps]
