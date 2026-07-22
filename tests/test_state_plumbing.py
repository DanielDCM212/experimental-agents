"""Golden-fixture tests for the code-driven state plumbing (D2/D3/D4) and the
Router's code dispatch.

These deliberately do NOT call a model -- they exercise the deterministic
parts of the pipeline (cache keys, format normalization, the loop-exit gate,
the repair-exhausted fallback, stale-state resets) and the RecipeRouter's
dispatch logic against fake classifier decisions and fake pipelines.

Run:  .venv\\Scripts\\python.exe tests\\test_state_plumbing.py
"""

import asyncio
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from google.genai.types import Blob, Content, Part  # noqa: E402

from diagram_agent import state_keys  # noqa: E402
from diagram_agent.cache import compute_cache_key  # noqa: E402
from diagram_agent.diagram_pipeline import (  # noqa: E402
    _after_agent_commit_and_cache,
    _before_agent_check_cache,
)
from diagram_agent.extract import extract_diagram_source  # noqa: E402
from diagram_agent.orchestrator import (  # noqa: E402
    RecipeRouter,
    _model_event,
    _strip_diagram_source,
    normalize_format,
)
from diagram_agent.validate import LoopExitGate, is_validation_failure  # noqa: E402


def _user_content(text: str) -> Content:
    return Content(role="user", parts=[Part(text=text)])


def _ctx(state: dict, user_content: Content | None = None):
    return types.SimpleNamespace(
        state=state,
        user_content=user_content,
        session=types.SimpleNamespace(state=state),
    )


# --------------------------------------------------------------------------
# Fakes for the Router's seams -- no model, no network.
# --------------------------------------------------------------------------


class _FakePipelineTool:
    """Stands in for an AgentTool-wrapped diagram pipeline."""

    def __init__(self, text: str = "diagram-source", valid: bool = True):
        self.text = text
        self.valid = valid
        self.requests: list[str] = []
        self.calls: list[dict] = []

    async def run_async(self, *, args, tool_context):
        self.requests.append(args["request"])
        self.calls.append(dict(args))
        tool_context.state.update(
            {state_keys.VALIDATION_RESULT: {"valid": self.valid, "errors": []}}
        )
        if self.valid:
            tool_context.state.update({state_keys.CURRENT_DIAGRAM: self.text})
        return self.text


class _FakeKnowledgeTool:
    def __init__(self, answer: str = "the answer"):
        self.answer = answer
        self.requests: list[str] = []

    async def run_async(self, *, args, tool_context):
        self.requests.append(args["request"])
        return self.answer


class _FakeAdvisor:
    """Writes a canned AdvisorTurn outcome into state, like the real one would."""

    def __init__(self, outcome: dict):
        self.name = "advisor"
        self.outcome = outcome
        self.calls = 0

    async def run_async(self, ctx):
        self.calls += 1
        ctx.session.state[state_keys.ADVISOR_OUTCOME] = self.outcome
        return
        yield  # pragma: no cover -- makes this an async generator


class _FakeResponder:
    def __init__(self):
        self.name = "respond"
        self.calls = 0

    async def run_async(self, ctx):
        self.calls += 1
        yield _model_event(self.name, "summary of the change")


class _FakeTranscriberTool:
    def __init__(self, inventory: str = "COMPONENTS:\n- web\nEDGES:\n- web -> db\nGROUPS:\n- none"):
        self.inventory = inventory
        self.calls: list[dict] = []

    async def run_async(self, *, args, tool_context):
        self.calls.append(dict(args))
        return self.inventory


def _router(
    state: dict,
    *,
    inline=None,
    grounded=None,
    knowledge=None,
    advisor=None,
    transcriber=None,
):
    router = RecipeRouter(
        name="orchestrator",
        advisor=advisor or _FakeAdvisor({"reply": "hi", "proposal": None}),
        responder=_FakeResponder(),
        knowledge_tool=knowledge or _FakeKnowledgeTool(),
        inline_tool=inline or _FakePipelineTool(),
        grounded_tool=grounded or _FakePipelineTool(),
        transcriber_tool=transcriber or _FakeTranscriberTool(),
    )
    return router, _ctx(state)


def _run(agen):
    async def collect():
        return [e async for e in agen]

    return asyncio.run(collect())


def _texts(events) -> list[str]:
    out = []
    for e in events:
        if e.content and e.content.parts:
            out.extend(p.text for p in e.content.parts if p.text)
    return out


# --------------------------------------------------------------------------
# Pipeline plumbing (D2/D3)
# --------------------------------------------------------------------------


def test_cache_key_is_deterministic():
    c = _user_content("draw the checkout flow")
    k1 = compute_cache_key(c, None, None)
    k2 = compute_cache_key(c, None, None)
    assert k1 == k2, "same input must hash to the same cache key"
    k3 = compute_cache_key(c, "some current diagram", None)
    assert k1 != k3, "different current_diagram must change the cache key"
    print("PASS: cache key determinism")


def test_format_normalization():
    cases = [
        ("mermaid", "mermaid"),
        ("Mermaid", "mermaid"),
        ("drawio", "drawio"),
        ("Draw.io", "drawio"),
        ("XML", "drawio"),
        ("something-else", "drawio"),  # unknown falls back to drawio
        (None, "drawio"),
        ("", "drawio"),
    ]
    for raw, expected in cases:
        got = normalize_format(raw)
        assert got == expected, f"{raw!r} -> expected {expected!r}, got {got!r}"
    print("PASS: format normalization")


def test_before_callback_clears_stale_loop_state():
    """A failed previous run must not leak into the next one."""
    state = {
        state_keys.VALIDATION_RESULT: {
            "valid": False,
            "errors": [{"message": "old failure", "severity": "fatal"}],
        },
        state_keys.GENERATED_CANDIDATE: "old failed candidate",
        state_keys.DRILLDOWN_COUNT: 3,  # budget exhausted by a previous generation
        state_keys.REPAIR_ATTEMPTS: 3,
    }
    ctx = _ctx(state, _user_content("a brand new request"))
    _before_agent_check_cache(ctx)
    assert state[state_keys.VALIDATION_RESULT] is None, "stale judgment must be cleared"
    assert state[state_keys.GENERATED_CANDIDATE] is None, "stale candidate must be cleared"
    assert state[state_keys.DRILLDOWN_COUNT] == 0, "drill-down budget is per-generation"
    assert state[state_keys.REPAIR_ATTEMPTS] == 0
    print("PASS: before-callback clears stale loop state")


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

    # Severity-aware: warnings alone must NOT fail the pipeline (observed
    # live: the validator rejected valid diagrams over stylistic warnings).
    warning_state = {
        state_keys.VALIDATION_RESULT: {
            "valid": False,
            "errors": [{"message": "style nit", "severity": "warning"}],
        }
    }
    events = asyncio.run(_run_gate(warning_state))
    assert len(events) == 1 and events[0].actions.escalate is True, (
        "warnings-only judgment must exit the loop as a success"
    )
    print("PASS: loop exit gate escalates on valid or warnings-only")


def test_is_validation_failure_severity_rules():
    assert not is_validation_failure({"valid": True, "errors": []})
    assert not is_validation_failure(
        {"valid": False, "errors": [{"message": "m", "severity": "warning"}]}
    )
    assert is_validation_failure(
        {"valid": False, "errors": [{"message": "m", "severity": "fatal"}]}
    )
    assert is_validation_failure({"valid": False, "errors": []}), (
        "invalid with no detail stays a failure, conservatively"
    )
    assert is_validation_failure(None)
    print("PASS: is_validation_failure severity rules")


def test_warning_only_judgment_still_commits():
    clean = "sequenceDiagram\n    participant A as a-service\n    A->>A: noop"
    state = {
        state_keys.CURRENT_FORMAT: "mermaid",
        state_keys.GENERATED_CANDIDATE: clean,
        state_keys.VALIDATION_RESULT: {
            "valid": False,
            "errors": [{"message": "stylistic opinion", "severity": "warning"}],
        },
        state_keys.CACHE_KEY: "k-warn",
    }
    ctx = _ctx(state)
    result = _after_agent_commit_and_cache(ctx)
    assert state[state_keys.CURRENT_DIAGRAM] == clean, (
        "a warnings-only judgment must not block the commit"
    )
    assert result.parts[0].text == clean
    print("PASS: warnings-only judgment still commits the diagram")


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
    committed = state[state_keys.CURRENT_DIAGRAM]
    ctx2 = _ctx(
        {
            state_keys.DIAGRAM_CACHE: dict(state[state_keys.DIAGRAM_CACHE]),
            state_keys.CURRENT_DIAGRAM: None,
        },
        _user_content("draw the checkout flow"),
    )
    short_circuit_2 = _before_agent_check_cache(ctx2)
    assert short_circuit_2 is not None, "repeating the exact same request should hit the cache"
    assert ctx2.state[state_keys.CURRENT_DIAGRAM] == committed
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


def test_extract_mermaid_candidate():
    """Regression: Generate wrapped its candidate in prose + repair narration."""
    raw = (
        "Here is the diagram:\n"
        "```mermaid\n"
        "sequenceDiagram:\n"
        "    participant A as a-service\n"
        "    participant B as b-service\n"
        "    A->>B: call\n"
        "```\n"
        "fixed errors:\n"
        "add postgres\n"
        "rename redis"
    )
    cleaned = extract_diagram_source(raw, "mermaid")
    assert cleaned == (
        "sequenceDiagram\n"
        "    participant A as a-service\n"
        "    participant B as b-service\n"
        "    A->>B: call"
    ), f"got: {cleaned!r}"

    # Idempotent on already-clean input.
    assert extract_diagram_source(cleaned, "mermaid") == cleaned
    print("PASS: mermaid extraction drops prose and normalizes the header")


def test_extract_mermaid_no_plausible_diagram_returns_unchanged():
    # The observed placeholder output: a header but no actual statements.
    placeholder = "sequenceDiagram:\n{diagramcode}"
    assert extract_diagram_source(placeholder, "mermaid") == placeholder, (
        "extraction must never invent validity -- the AI validator judges the raw text"
    )
    prose_only = "I could not generate a diagram for that request."
    assert extract_diagram_source(prose_only, "mermaid") == prose_only
    print("PASS: no plausible mermaid diagram -> raw text passes to the validator")


def test_extract_drawio_candidate():
    xml = (
        '<mxGraphModel dx="800" dy="600">\n'
        "  <root>\n"
        '    <mxCell id="0" />\n'
        '    <mxCell id="1" parent="0" />\n'
        "  </root>\n"
        "</mxGraphModel>"
    )
    raw = f"Here is the Draw.io XML you asked for:\n{xml}\nfixed errors:\nadded root cells"
    assert extract_diagram_source(raw, "drawio") == xml
    # No XML block at all -> unchanged for the validator to judge.
    assert extract_diagram_source("no xml here", "drawio") == "no xml here"
    print("PASS: drawio extraction keeps only the mxGraphModel block")


def test_commit_stores_extracted_candidate():
    dirty = (
        "sequenceDiagram\n"
        "    participant A as a-service\n"
        "    A->>A: noop\n"
        "fixed errors:\n"
        "add postgres"
    )
    state = {
        state_keys.CURRENT_FORMAT: "mermaid",
        state_keys.GENERATED_CANDIDATE: dirty,
        state_keys.VALIDATION_RESULT: {"valid": True, "errors": []},
        state_keys.CACHE_KEY: "k1",
    }
    ctx = _ctx(state)
    result = _after_agent_commit_and_cache(ctx)
    expected = "sequenceDiagram\n    participant A as a-service\n    A->>A: noop"
    assert state[state_keys.CURRENT_DIAGRAM] == expected, (
        "narration must never be committed to current_diagram"
    )
    assert state[state_keys.DIAGRAM_CACHE]["k1"] == expected, (
        "the cache must store the cleaned candidate too"
    )
    assert result.parts[0].text == expected
    print("PASS: commit path stores the extracted candidate")


# --------------------------------------------------------------------------
# Router dispatch (the code half of classify-then-dispatch)
# --------------------------------------------------------------------------


def test_plan_approve_applies_and_clears():
    inline = _FakePipelineTool(valid=True)
    router, ctx = _router(
        {state_keys.MODE: "plan", state_keys.PENDING_CHANGE: "swap the queue for SQS"},
        inline=inline,
    )
    events = _run(router._dispatch_plan(ctx, {"action": "approve"}))
    assert inline.requests == ["swap the queue for SQS"], (
        "the pipeline must receive the pending proposal verbatim from state"
    )
    assert ctx.session.state[state_keys.MODE] == "idle"
    assert ctx.session.state[state_keys.PENDING_CHANGE] is None
    assert router.responder.calls == 1, "a successful apply must be summarized for the user"
    assert events, "dispatch must yield events"
    print("PASS: plan approve applies pending change and clears plan mode")


def test_plan_approve_failure_keeps_proposal_pending():
    inline = _FakePipelineTool(text="Diagram generation failed validation.", valid=False)
    router, ctx = _router(
        {state_keys.MODE: "plan", state_keys.PENDING_CHANGE: "swap the queue for SQS"},
        inline=inline,
    )
    events = _run(router._dispatch_plan(ctx, {"action": "approve"}))
    assert ctx.session.state[state_keys.PENDING_CHANGE] == "swap the queue for SQS", (
        "a failed apply must NOT destroy the approved proposal"
    )
    assert ctx.session.state[state_keys.MODE] == "plan", "plan mode must survive a failed apply"
    assert any("still pending" in t for t in _texts(events)), (
        "the user must be told the proposal is still pending"
    )
    assert router.responder.calls == 0, "no success summary on a failed apply"
    print("PASS: plan approve failure keeps the proposal pending")


def test_plan_decline_clears_without_applying():
    inline = _FakePipelineTool()
    router, ctx = _router(
        {state_keys.MODE: "plan", state_keys.PENDING_CHANGE: "swap the queue for SQS"},
        inline=inline,
    )
    events = _run(router._dispatch_plan(ctx, {"action": "decline"}))
    assert inline.requests == [], "decline must not touch the diagram pipeline"
    assert ctx.session.state[state_keys.MODE] == "idle"
    assert ctx.session.state[state_keys.PENDING_CHANGE] is None
    assert any("unchanged" in t for t in _texts(events))
    print("PASS: plan decline clears plan mode without applying")


def test_plan_refine_goes_to_advisor_and_updates_proposal():
    advisor = _FakeAdvisor(
        {"reply": "Updated: use SQS instead.", "proposal": "Replace RabbitMQ with Amazon SQS"}
    )
    router, ctx = _router(
        {state_keys.MODE: "plan", state_keys.PENDING_CHANGE: "old proposal"},
        advisor=advisor,
    )
    events = _run(router._dispatch_plan(ctx, {"action": "refine", "request": "use SQS"}))
    assert advisor.calls == 1
    assert ctx.session.state[state_keys.PENDING_CHANGE] == "Replace RabbitMQ with Amazon SQS"
    assert "Updated: use SQS instead." in _texts(events)
    print("PASS: plan refine runs the advisor and updates the pending proposal")


def test_advisor_question_leaves_pending_untouched():
    advisor = _FakeAdvisor({"reply": "What is your latency budget?", "proposal": None})
    router, ctx = _router(
        {state_keys.MODE: "plan", state_keys.PENDING_CHANGE: "old proposal"},
        advisor=advisor,
    )
    _run(router._dispatch_plan(ctx, {"action": "refine", "request": "hmm"}))
    assert ctx.session.state[state_keys.PENDING_CHANGE] == "old proposal", (
        "a clarifying question must not become or erase the pending change"
    )
    print("PASS: advisor question leaves the pending proposal untouched")


def test_approve_with_nothing_pending_falls_back_to_advisor():
    advisor = _FakeAdvisor({"reply": "Nothing is pending yet.", "proposal": None})
    inline = _FakePipelineTool()
    router, ctx = _router({state_keys.MODE: "plan"}, advisor=advisor, inline=inline)
    _run(router._dispatch_plan(ctx, {"action": "approve"}))
    assert inline.requests == [], "nothing to apply -> pipeline must not run"
    assert advisor.calls == 1
    print("PASS: approve with nothing pending falls back to the advisor")


def test_main_knowledge_question_dispatch():
    knowledge = _FakeKnowledgeTool(answer="payments-api talks to Stripe.")
    router, ctx = _router({}, knowledge=knowledge)
    events = _run(
        router._dispatch_main(
            ctx,
            {"recipe": "knowledge_question", "request": "What does payments-api talk to?"},
        )
    )
    assert knowledge.requests == ["What does payments-api talk to?"]
    assert "payments-api talks to Stripe." in _texts(events)
    print("PASS: knowledge question dispatch")


def test_main_discussion_enters_plan_mode_and_runs_advisor():
    advisor = _FakeAdvisor({"reply": "Consider SQS.", "proposal": "Replace RabbitMQ with SQS"})
    router, ctx = _router({}, advisor=advisor)
    _run(
        router._dispatch_main(
            ctx, {"recipe": "architecture_discussion", "request": "modernize this"}
        )
    )
    assert ctx.session.state[state_keys.MODE] == "plan"
    assert advisor.calls == 1
    assert ctx.session.state[state_keys.PENDING_CHANGE] == "Replace RabbitMQ with SQS"
    print("PASS: discussion enters plan mode and runs the advisor")


def test_main_diagram_dispatch_routes_by_recipe_and_sets_format():
    inline = _FakePipelineTool()
    grounded = _FakePipelineTool()
    router, ctx = _router({}, inline=inline, grounded=grounded)
    _run(
        router._dispatch_main(
            ctx,
            {"recipe": "diagram_inline", "request": "web calls api", "format": "mermaid"},
        )
    )
    assert inline.requests == ["web calls api"]
    assert grounded.requests == []
    assert ctx.session.state[state_keys.CURRENT_FORMAT] == "mermaid"
    assert router.responder.calls == 1

    router2, ctx2 = _router({}, inline=inline, grounded=grounded)
    _run(
        router2._dispatch_main(
            ctx2,
            {"recipe": "diagram_from_knowledge", "request": "diagram Project 1", "format": None},
        )
    )
    assert grounded.requests == ["diagram Project 1"]
    assert ctx2.session.state[state_keys.CURRENT_FORMAT] == "drawio", (
        "no stated format must default to drawio"
    )
    print("PASS: diagram dispatch routes by recipe and sets format in code")


def _image_content(text: str, data: bytes) -> Content:
    return Content(
        role="user",
        parts=[
            Part(text=text),
            Part(inline_data=Blob(mime_type="image/png", data=data)),
        ],
    )


def test_cache_key_includes_attached_images():
    text_only = _user_content("replicate this diagram")
    with_img_a = _image_content("replicate this diagram", b"png-bytes-A")
    with_img_b = _image_content("replicate this diagram", b"png-bytes-B")

    k_text = compute_cache_key(text_only, None, None)
    k_a = compute_cache_key(with_img_a, None, None)
    k_b = compute_cache_key(with_img_b, None, None)
    assert k_text != k_a, "an attached image must change the cache key"
    assert k_a != k_b, "two different images with the same caption must not collide"
    assert k_a == compute_cache_key(_image_content("replicate this diagram", b"png-bytes-A"), None, None)
    print("PASS: cache key includes attached images")


def test_pipeline_receives_image_attachments_and_transcript():
    inline = _FakePipelineTool()
    transcriber = _FakeTranscriberTool(
        inventory="COMPONENTS:\n- mobile-app\nEDGES:\n- mobile-app -> api-gateway\nGROUPS:\n- vpc: api-gateway"
    )
    router, ctx = _router({}, inline=inline, transcriber=transcriber)
    ctx.user_content = _image_content("replicate this diagram", b"png-bytes")
    _run(
        router._dispatch_main(
            ctx, {"recipe": "diagram_inline", "request": "Replicate the provided diagram."}
        )
    )
    # Perception ran first, with the image.
    assert len(transcriber.calls) == 1
    assert transcriber.calls[0]["attachments"][0].inline_data.data == b"png-bytes"
    # The pipeline got the image AND the transcribed inventory in the request.
    call = inline.calls[-1]
    assert "attachments" in call, "the image must be forwarded to the pipeline"
    assert call["attachments"][0].inline_data.data == b"png-bytes"
    assert "mobile-app -> api-gateway" in call["request"], (
        "the transcribed inventory must be embedded in the pipeline request"
    )
    assert "vpc: api-gateway" in call["request"]
    assert ctx.session.state[state_keys.ROUTED_REQUEST] == "Replicate the provided diagram.", (
        "the responder-facing request stays the short original"
    )

    # Text-only turns keep the plain path: no transcription, no attachments.
    router2, ctx2 = _router({}, inline=inline, transcriber=transcriber)
    _run(router2._dispatch_main(ctx2, {"recipe": "diagram_inline", "request": "web calls api"}))
    assert len(transcriber.calls) == 1, "no transcription for text-only turns"
    assert "attachments" not in inline.calls[-1]
    assert inline.calls[-1]["request"] == "web calls api"
    print("PASS: image turns get transcription + attachments, text-only stays plain")


def test_strip_diagram_source():
    diagram = "sequenceDiagram\n    participant A as a-service\n    A->>A: noop"

    # Fenced block (the failure observed live in session d6545687).
    leaked = f"Here is the updated sequence diagram:\n\n```mermaid\n{diagram}\n```\nThe queue is now SQS."
    cleaned = _strip_diagram_source(leaked, diagram)
    assert "sequenceDiagram" not in cleaned and "->>" not in cleaned
    assert "The queue is now SQS." in cleaned

    # Unterminated fence swallowing to the end.
    cleaned = _strip_diagram_source(f"Updated!\n```mermaid\n{diagram}", diagram)
    assert cleaned == "Updated!"

    # Unfenced source lines, mermaid and drawio alike.
    cleaned = _strip_diagram_source(
        "Done.\nsequenceDiagram\nparticipant A\n<mxGraphModel dx=\"1\">\n</mxGraphModel>\nAll set.",
        None,
    )
    assert cleaned == "Done.\nAll set."

    # Nothing left after stripping -> empty, caller falls back.
    assert _strip_diagram_source(f"```mermaid\n{diagram}\n```", diagram) == ""
    print("PASS: diagram source stripping")


def test_strip_dot_code_leak():
    """Regression: session fc09179e -- the responder invented a Graphviz
    digraph (a language the pipeline never even produces) and pasted it."""
    leaked = """Here is the Draw.io diagram source code:

digraph {
    node[shape=box];
    edge[dir=both];

    MobileApp[label="Mobile App"];
    ApiGateway[label="API Gateway"];
    AuthMicroservice[label="Authentication Microservice (AWS Lambda)"];
    RedisSessionStore[label="Redis Session Store"];

    MobileApp -> ApiGateway;
    ApiGateway -> AuthMicroservice;
    AuthMicroservice -> RedisSessionStore;

    style = filled;
}

This diagram shows the proposed modern architecture with separate microservices for authentication, product data management, inventory tracking, and order processing. The Redis session store is also included in the diagram.

Note: You can copy and paste this code into Draw.io to generate the diagram."""
    cleaned = _strip_diagram_source(leaked, None)
    assert "digraph" not in cleaned
    assert "->" not in cleaned
    assert "label=" not in cleaned
    assert "{" not in cleaned and "}" not in cleaned
    assert "Here is the Draw.io diagram source code:" in cleaned
    assert "This diagram shows the proposed modern architecture" in cleaned
    assert "Note: You can copy and paste" in cleaned
    print("PASS: unfenced Graphviz DOT leak is stripped, prose kept")


def test_responder_leak_is_sanitized():
    class _LeakyResponder:
        name = "respond"

        async def run_async(self, ctx):
            yield _model_event(
                "respond",
                "Here is the updated diagram:\n```mermaid\nsequenceDiagram\n    A->>B: hi\n```\nAuth is now Cognito.",
            )

    inline = _FakePipelineTool(text="sequenceDiagram\n    A->>B: hi", valid=True)
    router, ctx = _router({}, inline=inline)
    object.__setattr__(router, "responder", _LeakyResponder())
    events = _run(
        router._dispatch_main(ctx, {"recipe": "diagram_inline", "request": "make it so"})
    )
    texts = _texts(events)
    assert any("Auth is now Cognito." in t for t in texts)
    assert not any("sequenceDiagram" in t for t in texts), (
        "raw diagram source must never reach the user from the responder"
    )
    print("PASS: responder diagram leak is sanitized in code")


def test_responder_empty_after_sanitizing_falls_back():
    class _SourceOnlyResponder:
        name = "respond"

        async def run_async(self, ctx):
            yield _model_event("respond", "```mermaid\nsequenceDiagram\n    A->>B: hi\n```")

    inline = _FakePipelineTool(valid=True)
    router, ctx = _router({}, inline=inline)
    object.__setattr__(router, "responder", _SourceOnlyResponder())
    events = _run(
        router._dispatch_main(ctx, {"recipe": "diagram_inline", "request": "web calls api"})
    )
    texts = _texts(events)
    assert any("web calls api" in t for t in texts), (
        "if the responder produced only source, the code fallback must confirm the applied request"
    )
    print("PASS: responder falls back to code-composed confirmation")


def test_main_diagram_failure_relays_pipeline_message():
    inline = _FakePipelineTool(text="Diagram generation failed validation.", valid=False)
    router, ctx = _router({}, inline=inline)
    events = _run(
        router._dispatch_main(ctx, {"recipe": "diagram_inline", "request": "web calls api"})
    )
    assert any("failed validation" in t for t in _texts(events))
    assert router.responder.calls == 0
    print("PASS: diagram failure relays the pipeline's honest message")


if __name__ == "__main__":
    test_cache_key_is_deterministic()
    test_format_normalization()
    test_before_callback_clears_stale_loop_state()
    test_loop_exit_gate_escalates_only_when_valid()
    test_is_validation_failure_severity_rules()
    test_warning_only_judgment_still_commits()
    test_cache_round_trip_and_commit()
    test_successful_commit_auto_resolves_plan_mode()
    test_repair_exhausted_fallback_preserves_current_diagram()
    test_extract_mermaid_candidate()
    test_extract_mermaid_no_plausible_diagram_returns_unchanged()
    test_extract_drawio_candidate()
    test_commit_stores_extracted_candidate()
    test_plan_approve_applies_and_clears()
    test_plan_approve_failure_keeps_proposal_pending()
    test_plan_decline_clears_without_applying()
    test_plan_refine_goes_to_advisor_and_updates_proposal()
    test_advisor_question_leaves_pending_untouched()
    test_approve_with_nothing_pending_falls_back_to_advisor()
    test_main_knowledge_question_dispatch()
    test_main_discussion_enters_plan_mode_and_runs_advisor()
    test_main_diagram_dispatch_routes_by_recipe_and_sets_format()
    test_cache_key_includes_attached_images()
    test_pipeline_receives_image_attachments_and_transcript()
    test_strip_diagram_source()
    test_strip_dot_code_leak()
    test_responder_leak_is_sanitized()
    test_responder_empty_after_sanitizing_falls_back()
    test_main_diagram_failure_relays_pipeline_message()
    print("\nAll tests passed.")
