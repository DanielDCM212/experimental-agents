"""Input-hash caching (D2): same instruction + same current_diagram + same
grounding context -> skip the loop entirely, return the cached candidate.
Exact reproducibility for the one case that matters most: repeating a request.
"""

import hashlib


def _extract_text(content) -> str:
    if content is None or not getattr(content, "parts", None):
        return ""
    return "".join(part.text or "" for part in content.parts if getattr(part, "text", None))


def compute_cache_key(user_content, current_diagram: str | None, grounding_context: str | None) -> str:
    instruction_text = _extract_text(user_content)
    payload = "\x1f".join([
        instruction_text.strip(),
        (current_diagram or "").strip(),
        (grounding_context or "").strip(),
    ])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
