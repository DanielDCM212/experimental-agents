"""Unit tests for A2A loop prevention (orchestrator.py).

Same philosophy as test_state_plumbing.py: no model, no network. These
exercise (1) _detect_knowledge_agent_caller, the before_agent_callback that
lifts the A2A caller-identity flag from run_config into session state, and
(2) the code-enforced override in _dispatch_main/_dispatch_plan that forces
diagram_inline (and blocks the advisor) once that flag is set -- the
guarantee that diagram_agent never calls back into the knowledge agent that
is calling it, regardless of what the classifier said.

Run:  .venv\\Scripts\\python.exe -m pytest tests\\test_knowledge_agent_loop_guard.py
"""

import asyncio
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from diagram_agent import state_keys  # noqa: E402
from diagram_agent.orchestrator import (  # noqa: E402
    RecipeRouter,
    _detect_knowledge_agent_caller,
)


# --------------------------------------------------------------------------
# _detect_knowledge_agent_caller
# --------------------------------------------------------------------------


def _callback_context(a2a_metadata=None, run_config="unset"):
    """Fakes the private surface _detect_knowledge_agent_caller reads:
    callback_context._invocation_context.run_config.custom_metadata, and
    callback_context.state (a plain dict, matching every other callback
    fake in this test suite)."""
    state = {}
    if run_config == "unset":
        run_config = types.SimpleNamespace(
            custom_metadata={"a2a_metadata": a2a_metadata} if a2a_metadata is not None else {}
        )
    invocation_context = types.SimpleNamespace(run_config=run_config)
    return types.SimpleNamespace(_invocation_context=invocation_context, state=state)


def test_detect_caller_sets_flag_when_tagged():
    ctx = _callback_context(a2a_metadata={"caller_agent": "knowledge_agent"})
    result = _detect_knowledge_agent_caller(ctx)
    assert result is None, "before_agent_callback must not short-circuit the run"
    assert ctx.state[state_keys.CALLER_IS_KNOWLEDGE_AGENT] is True
    print("PASS: caller-identity metadata sets the state flag")


def test_detect_caller_no_op_when_metadata_absent():
    ctx = _callback_context(a2a_metadata=None)
    _detect_knowledge_agent_caller(ctx)
    assert state_keys.CALLER_IS_KNOWLEDGE_AGENT not in ctx.state
    print("PASS: no A2A metadata at all -> no-op")


def test_detect_caller_no_op_for_other_caller_values():
    ctx = _callback_context(a2a_metadata={"caller_agent": "someone_else"})
    _detect_knowledge_agent_caller(ctx)
    assert state_keys.CALLER_IS_KNOWLEDGE_AGENT not in ctx.state
    print("PASS: a different caller_agent value -> no-op")


def test_detect_caller_no_op_when_run_config_missing():
    ctx = _callback_context(run_config=None)
    _detect_knowledge_agent_caller(ctx)
    assert state_keys.CALLER_IS_KNOWLEDGE_AGENT not in ctx.state
    print("PASS: run_config entirely absent (e.g. a non-A2A caller) -> no-op")


# --------------------------------------------------------------------------
# _dispatch_main / _dispatch_plan overrides
# --------------------------------------------------------------------------


class _FakePipelineTool:
    def __init__(self):
        self.requests: list[str] = []

    async def run_async(self, *, args, tool_context):
        self.requests.append(args["request"])
        tool_context.state.update(
            {state_keys.VALIDATION_RESULT: {"valid": True, "errors": []}}
        )
        tool_context.state.update({state_keys.CURRENT_DIAGRAM: "diagram-source"})
        return "diagram-source"


class _FakeKnowledgeTool:
    def __init__(self):
        self.requests: list[str] = []

    async def run_async(self, *, args, tool_context):
        self.requests.append(args["request"])
        return "the answer"


class _FakeAdvisor:
    def __init__(self):
        self.name = "advisor"
        self.calls = 0

    async def run_async(self, ctx):
        self.calls += 1
        ctx.session.state[state_keys.ADVISOR_OUTCOME] = {"reply": "hi", "proposal": None}
        return
        yield  # pragma: no cover -- makes this an async generator


class _FakeResponder:
    def __init__(self):
        self.name = "respond"
        self.calls = 0

    async def run_async(self, ctx):
        self.calls += 1
        from diagram_agent.orchestrator import _model_event

        yield _model_event(self.name, "summary of the change")


class _FakeTranscriberTool:
    async def run_async(self, *, args, tool_context):
        return ""


def _router(state: dict):
    router = RecipeRouter(
        name="orchestrator",
        advisor=_FakeAdvisor(),
        responder=_FakeResponder(),
        knowledge_tool=_FakeKnowledgeTool(),
        inline_tool=_FakePipelineTool(),
        grounded_tool=_FakePipelineTool(),
        transcriber_tool=_FakeTranscriberTool(),
    )
    ctx = types.SimpleNamespace(
        state=state,
        user_content=None,
        session=types.SimpleNamespace(state=state),
    )
    return router, ctx


def _run(agen):
    async def collect():
        return [e async for e in agen]

    return asyncio.run(collect())


def test_dispatch_main_forces_inline_over_diagram_from_knowledge():
    router, ctx = _router({state_keys.CALLER_IS_KNOWLEDGE_AGENT: True})
    _run(
        router._dispatch_main(
            ctx,
            {
                "recipe": "diagram_from_knowledge",
                "request": "diagram Project 1",
                "format": None,
            },
        )
    )
    assert router.inline_tool.requests == ["diagram Project 1"], (
        "the flag must force diagram_inline even when the classifier said diagram_from_knowledge"
    )
    assert router.grounded_tool.requests == [], "the grounded (knowledge-agent-calling) tool must never run"
    print("PASS: diagram_from_knowledge is forced to inline for the knowledge-agent caller")


def test_dispatch_main_forces_inline_over_knowledge_question():
    router, ctx = _router({state_keys.CALLER_IS_KNOWLEDGE_AGENT: True})
    _run(
        router._dispatch_main(
            ctx,
            {"recipe": "knowledge_question", "request": "what talks to what?"},
        )
    )
    assert router.knowledge_tool.requests == [], "the direct knowledge-agent call must never run"
    assert router.inline_tool.requests == ["what talks to what?"], (
        "the flag must force diagram_inline even for a knowledge_question verdict"
    )
    print("PASS: knowledge_question is forced to inline for the knowledge-agent caller")


def test_dispatch_main_forces_inline_over_architecture_discussion():
    router, ctx = _router({state_keys.CALLER_IS_KNOWLEDGE_AGENT: True})
    _run(
        router._dispatch_main(
            ctx,
            {"recipe": "architecture_discussion", "request": "how could this improve?"},
        )
    )
    assert router.advisor.calls == 0, "the advisor (holds its own knowledge connector) must never run"
    assert ctx.session.state.get(state_keys.MODE) != "plan", "must not enter plan mode for this caller"
    assert router.inline_tool.requests == ["how could this improve?"]
    print("PASS: architecture_discussion is forced to inline for the knowledge-agent caller")


def test_dispatch_main_untouched_without_the_flag():
    router, ctx = _router({})
    _run(
        router._dispatch_main(
            ctx,
            {"recipe": "diagram_from_knowledge", "request": "diagram Project 1"},
        )
    )
    assert router.grounded_tool.requests == ["diagram Project 1"], (
        "without the flag, routing must be completely unaffected"
    )
    print("PASS: normal routing is unaffected when the flag is absent")


def test_dispatch_plan_blocks_refine_for_knowledge_agent_caller():
    router, ctx = _router(
        {
            state_keys.CALLER_IS_KNOWLEDGE_AGENT: True,
            state_keys.MODE: "plan",
            state_keys.PENDING_CHANGE: "old proposal",
        }
    )
    events = _run(router._dispatch_plan(ctx, {"action": "refine", "request": "hmm"}))
    assert router.advisor.calls == 0, "refine must not reach the advisor for this caller"
    texts = [p.text for e in events if e.content for p in e.content.parts if p.text]
    assert any("not available for this caller" in t for t in texts)
    print("PASS: refine is blocked (not routed to the advisor) for the knowledge-agent caller")


def test_dispatch_plan_blocks_bare_approve_for_knowledge_agent_caller():
    router, ctx = _router(
        {state_keys.CALLER_IS_KNOWLEDGE_AGENT: True, state_keys.MODE: "plan"}
    )
    _run(router._dispatch_plan(ctx, {"action": "approve"}))
    assert router.advisor.calls == 0, "an approve with nothing pending falls to the advisor -- must be blocked too"
    print("PASS: bare approve (nothing pending) is blocked for the knowledge-agent caller")


def test_dispatch_plan_approve_with_pending_still_applies():
    router, ctx = _router(
        {
            state_keys.CALLER_IS_KNOWLEDGE_AGENT: True,
            state_keys.MODE: "plan",
            state_keys.PENDING_CHANGE: "swap the queue for SQS",
        }
    )
    _run(router._dispatch_plan(ctx, {"action": "approve"}))
    assert router.inline_tool.requests == ["swap the queue for SQS"], (
        "approve WITH a pending change never reaches the advisor in the first place -- must still apply"
    )
    print("PASS: approve with a pending change is unaffected by the guard")


def test_dispatch_plan_decline_still_works():
    router, ctx = _router(
        {
            state_keys.CALLER_IS_KNOWLEDGE_AGENT: True,
            state_keys.MODE: "plan",
            state_keys.PENDING_CHANGE: "swap the queue for SQS",
        }
    )
    _run(router._dispatch_plan(ctx, {"action": "decline"}))
    assert ctx.session.state[state_keys.MODE] == "idle"
    assert ctx.session.state[state_keys.PENDING_CHANGE] is None
    print("PASS: decline is unaffected by the guard")


if __name__ == "__main__":
    test_detect_caller_sets_flag_when_tagged()
    test_detect_caller_no_op_when_metadata_absent()
    test_detect_caller_no_op_for_other_caller_values()
    test_detect_caller_no_op_when_run_config_missing()
    test_dispatch_main_forces_inline_over_diagram_from_knowledge()
    test_dispatch_main_forces_inline_over_knowledge_question()
    test_dispatch_main_forces_inline_over_architecture_discussion()
    test_dispatch_main_untouched_without_the_flag()
    test_dispatch_plan_blocks_refine_for_knowledge_agent_caller()
    test_dispatch_plan_blocks_bare_approve_for_knowledge_agent_caller()
    test_dispatch_plan_approve_with_pending_still_applies()
    test_dispatch_plan_decline_still_works()
    print("\nAll tests passed.")
