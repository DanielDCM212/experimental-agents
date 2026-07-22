"""Golden-fixture tests for the code-driven state plumbing (D2/D3/D4).

These deliberately do NOT call a model -- they exercise the deterministic
parts of the pipeline (cache keys, format normalization, the loop-exit gate,
the repair-exhausted fallback) against fixed inputs and expected outputs.

Run:  .venv\\Scripts\\python.exe tests\\test_state_plumbing.py
"""

import asyncio
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from google.genai.types import Content, Part  # noqa: E402

from diagram_agent import state_keys  # noqa: E402
from diagram_agent.cache import compute_cache_key  # noqa: E402
from diagram_agent.diagram_pipeline import (  # noqa: E402
    _after_agent_commit_and_cache,
    _before_agent_check_cache,
)
from diagram_agent.orchestrator import (  # noqa: E402
    clear_plan_mode,
    enter_plan_mode,
    set_diagram_format,
)
from diagram_agent.validate import LoopExitGate  # noqa: E402


def _user_content(text: str) -> Content:
    return Content(role="user", parts=[Part(text=text)])


def _ctx(state: dict, user_content: Content | None = None):
    return types.SimpleNamespace(state=state, user_content=user_content)


def test_cache_key_is_deterministic():
    c = _user_content("draw the checkout flow")
    k1 = compute_cache_key(c, None, None)
    k2 = compute_cache_key(c, None, None)
    assert k1 == k2, "same input must hash to the same cache key"
    k3 = compute_cache_key(c, "some current diagram", None)
    assert k1 != k3, "different current_diagram must change the cache key"
    print("PASS: cache key determinism")


def test_format_normalization():
    tc = types.SimpleNamespace(state={})
    cases = [
        ("mermaid", "mermaid"),
        ("Mermaid", "mermaid"),
        ("drawio", "drawio"),
        ("Draw.io", "drawio"),
        ("XML", "drawio"),
        ("something-else", "drawio"),  # unknown falls back to drawio
    ]
    for raw, expected in cases:
        set_diagram_format(raw, tc)
        got = tc.state[state_keys.CURRENT_FORMAT]
        assert got == expected, f"{raw!r} -> expected {expected!r}, got {got!r}"
    print("PASS: format normalization")


def test_plan_mode_toggle():
    tc = types.SimpleNamespace(state={state_keys.PENDING_CHANGE: "swap the queue for Pub/Sub"})
    enter_plan_mode(tc)
    assert tc.state[state_keys.MODE] == "plan"
    clear_plan_mode(tc)
    assert tc.state[state_keys.MODE] == "idle"
    assert tc.state[state_keys.PENDING_CHANGE] is None
    print("PASS: plan mode toggle")


async def _run_gate(state: dict):
    gate = LoopExitGate(name="loop_exit_gate")
    ctx = types.SimpleNamespace(session=types.SimpleNamespace(state=state))
    return [e async for e in gate._run_async_impl(ctx)]


def test_loop_exit_gate_escalates_only_when_valid():
    valid_state = {state_keys.VALIDATION_RESULT: {"valid": True, "errors": []}}
    events = asyncio.run(_run_gate(valid_state))
    assert len(events) == 1 and events[0].actions.escalate is True
    assert valid_state[state_keys.REPAIR_ATTEMPTS] == 1

    invalid_state = {
        state_keys.VALIDATION_RESULT: {
            "valid": False,
            "errors": [{"message": "bad", "severity": "fatal"}],
        }
    }
    events = asyncio.run(_run_gate(invalid_state))
    assert len(events) == 1 and events[0].actions.escalate is False
    print("PASS: loop exit gate escalates only on valid=True")


def test_cache_round_trip_and_commit():
    state = {}
    ctx = _ctx(state, _user_content("draw the checkout flow"))

    short_circuit = _before_agent_check_cache(ctx)
    assert short_circuit is None, "first call must be a cache miss"

    state[state_keys.GENERATED_CANDIDATE] = "sequenceDiagram\n  A->>B: hi"
    state[state_keys.VALIDATION_RESULT] = {"valid": True, "errors": []}
    after_result = _after_agent_commit_and_cache(ctx)
    assert after_result is not None, "success path must return the committed diagram as content"
    assert after_result.parts[0].text == state[state_keys.GENERATED_CANDIDATE]
    assert state[state_keys.CURRENT_DIAGRAM] == state[state_keys.GENERATED_CANDIDATE]
    assert len(state[state_keys.DIAGRAM_CACHE]) == 1

    # Repeat the SAME original request (current_diagram was None at the time
    # of the first call) -- must be a cache hit and short-circuit the loop.
    ctx2 = _ctx({state_keys.DIAGRAM_CACHE: dict(state[state_keys.DIAGRAM_CACHE]), state_keys.CURRENT_DIAGRAM: None},
                _user_content("draw the checkout flow"))
    short_circuit_2 = _before_agent_check_cache(ctx2)
    assert short_circuit_2 is not None, "repeating the exact same request should hit the cache"
    assert ctx2.state[state_keys.CURRENT_DIAGRAM] == state[state_keys.GENERATED_CANDIDATE]
    print("PASS: cache round trip + commit")


def test_successful_commit_auto_resolves_plan_mode():
    state = {
        state_keys.MODE: "plan",
        state_keys.PENDING_CHANGE: "swap the queue for Pub/Sub",
        state_keys.GENERATED_CANDIDATE: "sequenceDiagram\n  A->>B: hi",
        state_keys.VALIDATION_RESULT: {"valid": True, "errors": []},
    }
    ctx = _ctx(state)
    _after_agent_commit_and_cache(ctx)
    assert state[state_keys.MODE] == "idle", "a successful apply must resolve plan mode on its own"
    assert state[state_keys.PENDING_CHANGE] is None, "the applied proposal must not linger in state"
    print("PASS: successful commit auto-resolves plan mode")


def test_repair_exhausted_fallback_preserves_current_diagram():
    state = {
        state_keys.CURRENT_DIAGRAM: "sequenceDiagram\n  A->>B: hi",
        state_keys.GENERATED_CANDIDATE: "not valid syntax",
        state_keys.VALIDATION_RESULT: {
            "valid": False,
            "errors": [{"message": "missing end", "severity": "fatal"}],
        },
    }
    ctx = _ctx(state)
    fallback = _after_agent_commit_and_cache(ctx)
    assert fallback is not None, "exhausted repair must override the response, not stay silent"
    assert state[state_keys.CURRENT_DIAGRAM] == "sequenceDiagram\n  A->>B: hi", (
        "must not overwrite the last-known-good diagram"
    )
    assert "missing end" in fallback.parts[0].text
    print("PASS: repair-exhausted fallback preserves current_diagram")


if __name__ == "__main__":
    test_cache_key_is_deterministic()
    test_format_normalization()
    test_plan_mode_toggle()
    test_loop_exit_gate_escalates_only_when_valid()
    test_cache_round_trip_and_commit()
    test_successful_commit_auto_resolves_plan_mode()
    test_repair_exhausted_fallback_preserves_current_diagram()
    print("\nAll tests passed.")
