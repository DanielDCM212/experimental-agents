"""Code-enforced extraction of pure diagram source from Generate's raw output.

The Generate model (llama3.1:8b) has been observed decorating its candidates
with prose: markdown fences, "sequenceDiagram:" pseudo-headers, and repair
narration appended after the code ("fixed errors: add postgres / ..."). The
AI validator is supposed to reject that but does not reliably. This module is
the inverse of the responder's _strip_diagram_source sanitizer: keep the
code, drop the prose, before anything downstream stores or judges it.

Extraction is best-effort and never invents validity: when no plausible
diagram is found, the original text is returned unchanged so the AI validator
judges the raw output and the repair loop reacts to *its* verdict.
"""

import re

_MX_BLOCK_RE = re.compile(r"<mxGraphModel\b.*?</mxGraphModel>", re.DOTALL)

# Tolerates the observed "sequenceDiagram:" pseudo-header; it is normalized
# to the bare keyword on extraction.
_MERMAID_HEADER_RE = re.compile(r"^\s*sequenceDiagram:?\s*$")

_MERMAID_KEYWORDS = frozenset({
    "participant", "actor", "box", "end", "loop", "alt", "else", "opt",
    "par", "and", "rect", "break", "critical", "note", "autonumber",
    "title", "activate", "deactivate",
})
_MERMAID_ARROW_MARKERS = ("->", "-)", "--)", "-x", "--x")


def _drop_fence_lines(text: str) -> str:
    """Removes markdown fence lines (```mermaid, ```) but keeps their content."""
    if "```" not in text:
        return text
    return "\n".join(
        line for line in text.splitlines() if not line.strip().startswith("```")
    )


def _is_mermaid_statement(line: str) -> bool:
    s = line.strip()
    if not s:
        return True
    first_token = re.split(r"[\s:]", s.lower(), 1)[0]
    if first_token in _MERMAID_KEYWORDS:
        return True
    return any(marker in s for marker in _MERMAID_ARROW_MARKERS)


def _extract_mermaid(text: str) -> str | None:
    lines = _drop_fence_lines(text).splitlines()
    start = None
    for i, line in enumerate(lines):
        if _MERMAID_HEADER_RE.match(line):
            start = i
            break
    if start is None:
        return None

    kept = ["sequenceDiagram"]
    for line in lines[start + 1:]:
        if not _is_mermaid_statement(line):
            break  # first prose line -- where "fixed errors:" narration starts
        kept.append(line)
    while kept and not kept[-1].strip():
        kept.pop()
    # A bare header with no statements is not a plausible diagram (e.g. the
    # observed "sequenceDiagram:\n{diagramcode}" placeholder output).
    return "\n".join(kept) if len(kept) > 1 else None


def _extract_drawio(text: str) -> str | None:
    match = _MX_BLOCK_RE.search(text)
    return match.group(0) if match else None


def extract_diagram_source(text: str, fmt: str) -> str:
    """Returns just the diagram code from raw model output, or the input
    unchanged when no plausible diagram is found."""
    if not text:
        return text
    extracted = (
        _extract_drawio(text) if fmt == "drawio" else _extract_mermaid(text)
    )
    return extracted if extracted is not None else text
