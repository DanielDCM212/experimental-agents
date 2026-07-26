"""Unit tests for the code-enforced edge-count gate (validate.py).

Same philosophy as test_state_plumbing.py: these are pure functions over
strings/dicts, so they're tested directly with no model call. The gate is
the deterministic backstop behind the "wrong edges when replicating an
image" fix -- it now fails on ANY count mismatch (too few OR too many),
not just undercounts, so a hallucinated extra edge forces a repair
iteration instead of silently passing.

Run:  .venv\\Scripts\\python.exe -m pytest tests\\test_edge_fidelity_gate.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from diagram_agent import state_keys  # noqa: E402
from diagram_agent.validate import (  # noqa: E402
    _apply_edge_count_gate,
    _count_candidate_edges,
    _count_inventory_edges,
)

MERMAID_INVENTORY = """
COMPONENTS:
- mobile-app
- api-gateway
- auth-service

EDGES:
- mobile-app -> api-gateway
- api-gateway -> auth-service

GROUPS:
- none
""".strip()

DRAWIO_INVENTORY = """
COMPONENTS:
- checkout-web
- payments-api

EDGES:
- checkout-web -> payments-api

GROUPS:
- none
""".strip()

VALID_MERMAID_CANDIDATE = (
    "sequenceDiagram\n"
    "    participant M as mobile-app\n"
    "    participant A as api-gateway\n"
    "    participant S as auth-service\n"
    "    M->>A: request\n"
    "    A->>S: validate\n"
)

DRAWIO_CANDIDATE_ONE_EDGE = (
    '<mxGraphModel><root><mxCell id="0" />'
    '<mxCell id="1" parent="0" />'
    '<mxCell id="checkout-web" vertex="1" parent="1" />'
    '<mxCell id="payments-api" vertex="1" parent="1" />'
    '<mxCell id="e1" edge="1" parent="1" source="checkout-web" target="payments-api" />'
    "</root></mxGraphModel>"
)


def test_count_inventory_edges_counts_only_the_edges_section():
    assert _count_inventory_edges(MERMAID_INVENTORY) == 2
    assert _count_inventory_edges(DRAWIO_INVENTORY) == 1
    print("PASS: inventory edge counting only reads the EDGES: section")


def test_count_candidate_edges_mermaid_and_drawio():
    assert _count_candidate_edges(VALID_MERMAID_CANDIDATE, "mermaid") == 2
    assert _count_candidate_edges(DRAWIO_CANDIDATE_ONE_EDGE, "drawio") == 1
    print("PASS: candidate edge counting matches per-format arrow/edge syntax")


def test_gate_passes_through_when_no_image_this_turn():
    state = {
        state_keys.IMAGE_INVENTORY: None,
        state_keys.GENERATED_CANDIDATE: "sequenceDiagram\n  A->>B: hi\n  A->>C: hi\n  A->>D: hi",
    }
    result = {"valid": True, "errors": []}
    got = _apply_edge_count_gate(state, result)
    assert got is result, "no image this turn -> gate must be a no-op"
    print("PASS: gate is a no-op when no image was attached this turn")


def test_gate_passes_when_counts_match_exactly():
    state = {
        state_keys.IMAGE_INVENTORY: MERMAID_INVENTORY,
        state_keys.CURRENT_FORMAT: "mermaid",
        state_keys.GENERATED_CANDIDATE: VALID_MERMAID_CANDIDATE,
    }
    result = {"valid": True, "errors": []}
    got = _apply_edge_count_gate(state, result)
    assert got == {"valid": True, "errors": []}
    print("PASS: matching edge count leaves the validator's judgment untouched")


def test_gate_fails_on_undercount_dropped_edge():
    """Regression: Generate silently dropping an edge from the source image."""
    dropped = (
        "sequenceDiagram\n"
        "    participant M as mobile-app\n"
        "    participant A as api-gateway\n"
        "    participant S as auth-service\n"
        "    M->>A: request\n"
    )
    state = {
        state_keys.IMAGE_INVENTORY: MERMAID_INVENTORY,
        state_keys.CURRENT_FORMAT: "mermaid",
        state_keys.GENERATED_CANDIDATE: dropped,
    }
    result = {"valid": True, "errors": []}
    got = _apply_edge_count_gate(state, result)
    assert got["valid"] is False
    assert got["errors"][0]["severity"] == "fatal"
    assert "2 edges" in got["errors"][0]["message"]
    assert "has 1" in got["errors"][0]["message"]
    print("PASS: gate fails when the candidate has fewer edges than the transcription")


def test_gate_fails_on_overcount_invented_edge():
    """The fix: a hallucinated extra edge must now also fail the gate, not
    just an undercount. Regression for 'nodes connected where there is no
    edge in the source image'."""
    invented = (
        "sequenceDiagram\n"
        "    participant M as mobile-app\n"
        "    participant A as api-gateway\n"
        "    participant S as auth-service\n"
        "    M->>A: request\n"
        "    A->>S: validate\n"
        "    M->>S: unrelated invented call\n"
    )
    state = {
        state_keys.IMAGE_INVENTORY: MERMAID_INVENTORY,
        state_keys.CURRENT_FORMAT: "mermaid",
        state_keys.GENERATED_CANDIDATE: invented,
    }
    result = {"valid": True, "errors": []}
    got = _apply_edge_count_gate(state, result)
    assert got["valid"] is False, "an extra/invented edge must fail the gate"
    assert got["errors"][0]["severity"] == "fatal"
    assert "has 3" in got["errors"][0]["message"]
    assert "not listed" in got["errors"][0]["message"] or "invent" in got["errors"][0]["message"]
    print("PASS: gate fails when the candidate has more edges than the transcription")


def test_gate_preserves_existing_errors_from_the_ai_validator():
    state = {
        state_keys.IMAGE_INVENTORY: DRAWIO_INVENTORY,
        state_keys.CURRENT_FORMAT: "drawio",
        state_keys.GENERATED_CANDIDATE: "<mxGraphModel><root></root></mxGraphModel>",
    }
    result = {
        "valid": False,
        "errors": [{"message": "malformed XML", "severity": "fatal"}],
    }
    got = _apply_edge_count_gate(state, result)
    messages = [e["message"] for e in got["errors"]]
    assert "malformed XML" in messages, "the AI validator's own errors must not be dropped"
    assert len(got["errors"]) == 2, "the count-mismatch error is appended, not a replacement"
    print("PASS: gate appends to (not replaces) the AI validator's existing errors")


if __name__ == "__main__":
    test_count_inventory_edges_counts_only_the_edges_section()
    test_count_candidate_edges_mermaid_and_drawio()
    test_gate_passes_through_when_no_image_this_turn()
    test_gate_passes_when_counts_match_exactly()
    test_gate_fails_on_undercount_dropped_edge()
    test_gate_fails_on_overcount_invented_edge()
    test_gate_preserves_existing_errors_from_the_ai_validator()
    print("\nAll tests passed.")
