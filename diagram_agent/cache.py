"""Input-hash caching (D2): same instruction + same current_diagram + same
grounding context (+ same attached images, if any) -> skip the loop entirely,
return the cached candidate. Exact reproducibility for the one case that
matters most: repeating a request.
"""

import hashlib


def _extract_text(content) -> str:
    if content is None or not getattr(content, "parts", None):
        return ""
    return "".join(part.text or "" for part in content.parts if getattr(part, "text", None))


def _attachment_digests(content) -> str:
    """Digest of any attached binary parts (e.g. a pasted PNG the diagram
    should replicate). Two different images with the same caption must not
    collide on the same cache entry."""
    if content is None or not getattr(content, "parts", None):
        return ""
    digests = []
    for part in content.parts:
        blob = getattr(part, "inline_data", None)
        data = getattr(blob, "data", None) if blob is not None else None
        if not data:
            continue
        if isinstance(data, str):
            data = data.encode("utf-8")
        digests.append(hashlib.sha256(data).hexdigest())
    return ",".join(digests)


def compute_cache_key(user_content, current_diagram: str | None, grounding_context: str | None) -> str:
    instruction_text = _extract_text(user_content)
    payload_parts = [
        instruction_text.strip(),
        (current_diagram or "").strip(),
        (grounding_context or "").strip(),
    ]
    # Appended only when present, so text-only requests keep the exact keys
    # they hashed to before attachments existed.
    attachments = _attachment_digests(user_content)
    if attachments:
        payload_parts.append(attachments)
    payload = "\x1f".join(payload_parts)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
