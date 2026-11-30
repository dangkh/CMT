from __future__ import annotations

from typing import Any, Dict

from bt4rec.common.text import clean_text
from bt4rec.taxonomy import normalize_mechanism, normalize_scope


def how_only(raw: Dict[str, Any]) -> Dict[str, str]:
    """Uniform mechanism/scope/trajectory; no user IDs, IDs, content or probabilities."""
    raw = raw or {}
    s = clean_text(raw.get('trajectory_signature') or raw.get('behavior_signature')
                   or raw.get('canonical_behavior_signature') or raw.get('representative_signature'))
    m = clean_text(raw.get('mechanism'))
    scope = clean_text(raw.get('scope'))
    if not all([s, m, scope]):
        raise ValueError(f'HOW missing mechanism/scope/signature: {raw}')
    return {'mechanism': normalize_mechanism(m), 'scope': normalize_scope(scope),
            'trajectory_signature': s}
