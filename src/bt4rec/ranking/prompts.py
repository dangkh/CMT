from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

# content_rule (Books, `content_rule: true` in the dataset config): the history is matched at content level
# instead of being "supporting context and tie-breaking evidence" (on Books the title cosine alone is as strong as
# the LLM). The same text is used by every mode of the run.
CONTENT_RULE_TEXT = (
    "- CONTENT MATCH: a candidate whose title/category closely matches a history item (same series,\n"
    "  same author, same specific topic or subgenre) is strong evidence for the next choice. Check every\n"
    "  history item, not only the latest ones.\n")


def format_history(
    items: List[Dict[str, str]],
) -> str:
    return "\n".join(
        f"{i}. {x['title']} | {x['category']}"
        for i, x in enumerate(
            items,
            start=1,
        )
    )


def format_candidates(
    items: List[Dict[str, str]],
) -> str:
    """
    Candidate labels are an output interface only.  Raw item IDs are intentionally
    hidden from the ranking prompt so Qwen never has to copy Amazon/MovieLens IDs.
    """
    return "\n".join(
        f"[C{i:02d}] {x['title']} | {x['category']}"
        for i, x in enumerate(
            items,
            start=1,
        )
    )


def build_rank_prompt(
    *,
    history_items: List[Dict[str, str]],
    candidate_items: List[Dict[str, str]],
    latest_behavior: Optional[Dict[str, Any]],
    predicted_transition: Optional[
        List[Dict[str, Any]]
    ],
    content_rule: bool = False,
) -> str:
    """
    ONE controlled template for Native / Latest-only / Tree.

    The only difference across conditions is which evidence blocks are populated.
    Candidate labels C01..Cxx are used only as stable ranking handles.
    """
    n = len(candidate_items)

    latest_block = (
        "Not provided."
    )
    if latest_behavior is not None:
        latest_block = json.dumps(
            {
                "recommendation_behavior": (
                    latest_behavior.get(
                        "recommendation_behavior",
                        "",
                    )
                ),
                "semantic_focus": (
                    latest_behavior.get(
                        "semantic_focus",
                        [],
                    )
                ),
            },
            ensure_ascii=False,
            indent=2,
        )

    transition_block = (
        "Not provided."
    )
    if predicted_transition:
        transition_block = json.dumps(
            predicted_transition,
            ensure_ascii=False,
            indent=2,
        )

    if n == 20:
        example = (
            "[C07, C03, C12, C01, C18, C05, C09, C14, C02, C20, "
            "C11, C06, C16, C04, C13, C08, C19, C10, C15, C17]"
        )
    else:
        example_order = (
            list(range(2, n + 1, 2))
            + list(range(1, n + 1, 2))
        )
        example = (
            "["
            + ", ".join(
                f"C{x:02d}"
                for x in example_order
            )
            + "]"
        )

    if content_rule:
        history_rule = CONTENT_RULE_TEXT + (
            "- Use the behavior and the transition to decide WHICH part of the history the next choice is\n"
            "  most likely to continue, return to or move away from.\n")
        content_step = ("   Then prefer candidates that match, in content (series, author, topic), the part of the\n"
                        "   history that this expected preference continues or returns to.\n")
    else:
        history_rule = "- Use recent history as supporting context and tie-breaking evidence.\n"
        content_step = ""

    return f"""You are ranking candidate items for the user's NEXT choice.

AVAILABLE SIGNALS

1) RECENT HISTORY
This is the user's observed item history.

{format_history(history_items)}

2) LATEST OBSERVED BEHAVIOR — WHAT the user currently prefers
{latest_block}

3) PREDICTED NEXT TRANSITION — HOW the current preference is expected to evolve
{transition_block}

INTERPRETATION RULES
- Use only the signals that are provided.
- The LATEST OBSERVED BEHAVIOR is the semantic anchor: it describes WHAT content
  the target user currently prefers.
- If a PREDICTED NEXT TRANSITION is provided, interpret it RELATIVE TO the latest
  observed behavior. It describes HOW the current preference is expected to evolve,
  not a specific content identity.
- Do NOT replace the target user's semantic preference with content from another user.
- If multiple predicted transitions are provided, earlier entries have higher
  collaborative probability and should receive more weight.
{history_rule}- Candidate input order is RANDOM and has no ranking meaning.
- Base matching only on information actually shown in history, behavior, transition,
  title, and category.
- CANDIDATE LABELS (C01, C02, ...) are arbitrary handles and carry no preference signal.

CANDIDATE ITEMS

{format_candidates(candidate_items)}

DECISION PROCEDURE
1. Infer the target user's current semantic preference from the available personal evidence.
2. If a predicted transition is provided, apply its mechanism/scope/trajectory to that
   current semantic preference.
{content_step}3. Rank candidates that best instantiate the resulting expected NEXT preference.
4. Rank all remaining candidates by decreasing compatibility.

OUTPUT REQUIREMENTS
- Rank ALL {n} candidate labels exactly once.
- Use ONLY C01, C02, ..., C{n:02d}.
- Do NOT output bare integers such as 1, 2, 3.
- Do NOT repeat any candidate label.
- Do NOT omit any candidate label.
- Return one JSON object with "ranking" and "reasoning" fields.
- "ranking" must be a list of exactly {n} quoted candidate labels, best first.
- "reasoning" must be one short sentence (at most 25 words).
- Do not output item IDs, item titles in the ranking list, code fences or a second answer.
- Apostrophes do not need escaping in JSON strings.
Return ALL labels; do not stop after the top few candidates.
"""


def controlled_prompt(history_items, candidate_items, latest, how, content_rule=False):
    """The ranking template with section 3 holding the HOW guidance (the template of the original paper)."""
    prompt = build_rank_prompt(history_items=history_items, candidate_items=candidate_items,
                               latest_behavior=latest, predicted_transition=None, content_rule=content_rule)
    old = '3) PREDICTED NEXT TRANSITION — HOW the current preference is expected to evolve\nNot provided.'
    val = (json.dumps(how, ensure_ascii=False, indent=2) if how is not None else 'Not provided.')
    new = '3) ADDITIONAL BEHAVIOR GUIDANCE — possible HOW evolution of the current preference\n' + val
    if prompt.count(old) != 1:
        raise RuntimeError('bt4rec base ranking template changed; cannot build controlled prompt')
    prompt = prompt.replace(old, new, 1)
    prompt = prompt.replace('If a PREDICTED NEXT TRANSITION is provided,',
                            'If ADDITIONAL BEHAVIOR GUIDANCE is provided,')
    prompt = prompt.replace('If multiple predicted transitions are provided, earlier entries have higher\n'
                            '  collaborative probability and should receive more weight.\n', '')
    prompt = prompt.replace('If a predicted transition is provided, apply its mechanism/scope/trajectory to that',
                            'If additional behavior guidance is provided, apply its mechanism/scope/trajectory to that')
    # Prompt has the same rule for source and Tree, and does not identify condition.
    assert 'PREDICTED NEXT TRANSITION' not in prompt
    assert 'higher collaborative probability' not in prompt
    return prompt


# ---- History-anchored template (default of bt4rec.cli.run) ----
# Same sections as controlled_prompt; only the evidence priority changes: the item history is
# the primary evidence (matched directly at title level), the WHAT summary is a possibly lossy
# aid, and HOW guidance is unchanged. Motivation: on Video_Games the WHAT summary drops
# franchise / platform, and the controlled rule "history = tie-breaking evidence" hurt.
_HIST_REPLACEMENTS = (
    ("This is the user's observed item history.\n",
     "This is the user's observed item history (older to newer). It is the PRIMARY evidence.\n"),
    ("- The LATEST OBSERVED BEHAVIOR is the semantic anchor: it describes WHAT content\n"
     "  the target user currently prefers.\n",
     "- RECENT HISTORY is the primary evidence. Match candidates directly against the history\n"
     "  titles: the same series/franchise, creator/artist, platform/format and item type\n"
     "  (e.g. a game vs. an accessory) are strong signals.\n"
     "- The LATEST OBSERVED BEHAVIOR is a short, possibly lossy summary of the latest items;\n"
     "  use it together with the history, never instead of it.\n"),
    # controlled_prompt deletes the "multiple predicted transitions" rule but keeps its "- ",
    # so the base line reads "- - Use recent history ..."; drop the whole line here.
    ("- - Use recent history as supporting context and tie-breaking evidence.\n", ""),
    ("1. Infer the target user's current semantic preference from the available personal evidence.\n",
     "1. Infer the target user's current preference from the history first, refined by the\n"
     "   latest behavior summary.\n"),
    ("3. Rank candidates that best instantiate the resulting expected NEXT preference.\n",
     "3. Rank candidates that best match the resulting expected NEXT preference, preferring\n"
     "   direct title-level matches with the history.\n"),
)


def controlled_hist_prompt(history_items, candidate_items, latest, how):
    """controlled_prompt with the item history as the primary evidence (see _HIST_REPLACEMENTS)."""
    prompt = controlled_prompt(history_items, candidate_items, latest, how)
    for old, new in _HIST_REPLACEMENTS:
        if prompt.count(old) != 1:
            raise RuntimeError(f'controlled template changed; cannot build the history-anchored prompt: {old[:50]!r}')
        prompt = prompt.replace(old, new, 1)
    return prompt


# ---- Collaborative shortlist (CoMemTree) ----
SHORTLIST_NOTE = ('The candidates below are a shortlist chosen by collaborative memory and are LISTED BEST FIRST: C01 '
                  'is the candidate whose relation to the history best matches what users in the same situation chose '
                  'next, then C02, and so on. This order is a strong prior that is usually right: keep it unless your '
                  'own judgment of content fit with the history clearly prefers another candidate.')
_ORDERED_RULES = (('- Candidate input order is RANDOM and has no ranking meaning.',
                   '- Candidates are listed best first by collaborative memory (see the note above).'),
                  ('- CANDIDATE LABELS (C01, C02, ...) are arbitrary handles and carry no preference signal.',
                   '- CANDIDATE LABELS follow the collaborative-memory order (C01 = its best).'))


def ordered_shortlist_prompt(history_items, shortlist_items, latest, how, template='hist'):
    """Shortlist listed in the scorer's order (best first); the same text for every score source."""
    build = controlled_hist_prompt if template == 'hist' else controlled_prompt
    p = build(history_items, shortlist_items, latest, {**how, 'shortlist_note': SHORTLIST_NOTE})
    for old, new in _ORDERED_RULES:
        if p.count(old) != 1:
            raise RuntimeError(f'ordered shortlist: prompt rule not found once: {old!r}')
        p = p.replace(old, new, 1)
    return p
