"""Unit test for Generate's repair-retry temperature escalation
(generate.py:_escalate_temperature_on_retry).

Pure function over a fake callback_context/llm_request, no model call: the
first repair attempt must stay at temperature 0 (deterministic, matching
every other agent), later attempts must escalate so the repair loop has
room to diverge from a stuck answer instead of reproducing the same
mistake, capped well below "creative".

Run:  .venv\\Scripts\\python.exe -m pytest tests\\test_generate_retry_temperature.py
"""

import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from diagram_agent import state_keys  # noqa: E402
from diagram_agent.generate import _escalate_temperature_on_retry  # noqa: E402


def _ctx(repair_attempts: int):
    return types.SimpleNamespace(state={state_keys.REPAIR_ATTEMPTS: repair_attempts})


def _request(initial_temperature: float = 0):
    config = types.SimpleNamespace(temperature=initial_temperature)
    return types.SimpleNamespace(config=config)


def test_first_attempt_stays_deterministic():
    request = _request()
    result = _escalate_temperature_on_retry(_ctx(0), request)
    assert result is None, "before_model_callback must not short-circuit the call"
    assert request.config.temperature == 0, "the first attempt must stay fully deterministic"
    print("PASS: first repair attempt (repair_attempts=0) stays at temperature 0")


def test_retries_escalate_and_cap():
    cases = [(1, 0.2), (2, 0.4), (3, 0.4), (10, 0.4)]
    for attempts, expected in cases:
        request = _request()
        _escalate_temperature_on_retry(_ctx(attempts), request)
        assert request.config.temperature == expected, (
            f"repair_attempts={attempts}: expected temperature {expected}, "
            f"got {request.config.temperature}"
        )
    print("PASS: retries escalate temperature, capped at 0.4")


def test_missing_repair_attempts_defaults_to_first_attempt():
    request = _request()
    ctx = types.SimpleNamespace(state={})
    _escalate_temperature_on_retry(ctx, request)
    assert request.config.temperature == 0, (
        "no repair_attempts in state (e.g. a non-repair-loop caller) must "
        "not be treated as a retry"
    )
    print("PASS: absent repair_attempts state is treated as the first attempt")


if __name__ == "__main__":
    test_first_attempt_stays_deterministic()
    test_retries_escalate_and_cap()
    test_missing_repair_attempts_defaults_to_first_attempt()
    print("\nAll tests passed.")
