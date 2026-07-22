"""Wires Generate -> Validate -> LoopExitGate into the bounded repair loop
described in Fig. 2/3/4 of the architecture doc, plus the D2 determinism
levers that sit around it: edit-in-place is already handled inside Generate's
instruction (generate.py); this module adds the other two -- committing
current_diagram on success, and input-hash caching.
"""

from google.genai.types import Content, Part

from diagram_agent import state_keys
from diagram_agent.cache import compute_cache_key
from diagram_agent.generate import build_generate_agent
from diagram_agent.validate import LoopExitGate, build_validator_agent
from diagram_agent.workflow_agents import RepairLoop

MAX_REPAIR_ITERATIONS = 3


def _before_agent_check_cache(callback_context):
    ctx = callback_context
    ctx.state[state_keys.REPAIR_ATTEMPTS] = 0  # fresh count for this invocation

    current = ctx.state.get(state_keys.CURRENT_DIAGRAM)
    grounding = ctx.state.get(state_keys.GROUNDING_CONTEXT)
    key = compute_cache_key(ctx.user_content, current, grounding)
    ctx.state["_cache_key"] = key  # stashed for the after-callback to reuse

    cache = ctx.state.get(state_keys.DIAGRAM_CACHE, {})
    cached = cache.get(key)
    if cached is None:
        return None  # cache miss: run the loop normally

    # Cache hit: short-circuit the whole loop, state stays consistent with a
    # normal successful run so downstream code doesn't need to special-case it.
    ctx.state[state_keys.GENERATED_CANDIDATE] = cached
    ctx.state[state_keys.CURRENT_DIAGRAM] = cached
    ctx.state[state_keys.VALIDATION_RESULT] = {"valid": True, "errors": []}
    return Content(role="model", parts=[Part(text=cached)])


def _after_agent_commit_and_cache(callback_context):
    ctx = callback_context
    result = ctx.state.get(state_keys.VALIDATION_RESULT) or {}
    if not result.get("valid"):
        # Repair exhausted without success: current_diagram is left
        # untouched (last-known-good fallback), and the tool's return text
        # is overridden here so the Orchestrator has something honest to
        # relay instead of Validate's raw structured judgment.
        had_prior = bool(ctx.state.get(state_keys.CURRENT_DIAGRAM))
        error_texts = [e.get("message", "") for e in result.get("errors", [])]
        detail = f" Last reported issue: {error_texts[-1]}" if error_texts else ""
        message = (
            "Diagram generation failed validation after repeated attempts."
            + (" The previous diagram is unchanged." if had_prior else " No diagram was produced.")
            + detail
        )
        return Content(role="model", parts=[Part(text=message)])

    candidate = ctx.state.get(state_keys.GENERATED_CANDIDATE, "")
    ctx.state[state_keys.CURRENT_DIAGRAM] = candidate

    key = ctx.state.get("_cache_key")
    if key:
        cache = dict(ctx.state.get(state_keys.DIAGRAM_CACHE, {}))
        cache[key] = candidate
        ctx.state[state_keys.DIAGRAM_CACHE] = cache

    # A successful edit while a plan-mode proposal was pending means that
    # proposal has now been applied -- resolve plan mode here as a
    # code-enforced guarantee, rather than relying on the Orchestrator to
    # remember a separate clear_plan_mode call afterward (observed in
    # practice to sometimes get dropped by the local model).
    if ctx.state.get(state_keys.MODE) == "plan":
        ctx.state[state_keys.MODE] = "idle"
        ctx.state[state_keys.PENDING_CHANGE] = None

    # Without this, the last event carrying content is Validate's raw JSON
    # judgment (LoopExitGate yields none), so the pipeline's caller -- the
    # Orchestrator -- never actually sees the diagram it just committed and
    # has nothing grounded to summarize from.
    return Content(role="model", parts=[Part(text=candidate)])


def build_diagram_generation_loop(
    name: str = "diagram_generation_loop",
    generate_tools: list | None = None,
) -> RepairLoop:
    """`generate_tools` lets Phase 5 pass the Knowledge Connector through to Generate."""
    return RepairLoop(
        name=name,
        sub_agents=[
            build_generate_agent(tools=generate_tools),
            build_validator_agent(),
            LoopExitGate(name="loop_exit_gate"),
        ],
        max_iterations=MAX_REPAIR_ITERATIONS,
        before_agent_callback=_before_agent_check_cache,
        after_agent_callback=_after_agent_commit_and_cache,
    )
