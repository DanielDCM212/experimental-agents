"""Orchestrator (§2/§4): AI classifies, code dispatches.

The previous design was a coordinator LlmAgent holding every capability as a
tool, steered by prose recipes -- and the recipes kept being violated under
multi-turn pressure (three separate code-enforced patches accumulated as
evidence). This version finishes that migration: a small classifier agent
emits a *typed* decision (RouteDecision / PlanTurnDecision via output_schema,
the same pattern ValidationResult already uses), and plain code routes it.

What stays AI: classification, generation, validation, the advisor's
judgment, and the user-facing summary. What becomes code: which recipe runs,
the plan-mode override, format normalization, and pending-proposal
bookkeeping -- none of which a model can now get wrong.
"""

import re
from collections.abc import AsyncGenerator
from contextlib import aclosing
from typing import Any

from google.adk.agents import Agent, BaseAgent
from google.adk.agents.context import Context
from google.adk.agents.invocation_context import InvocationContext
from google.adk.agents.readonly_context import ReadonlyContext
from google.adk.events import Event, EventActions
from google.adk.models.lite_llm import LiteLlm
from google.adk.tools.agent_tool import AgentTool
from google.genai.types import Content, GenerateContentConfig, Part

from diagram_agent import state_keys
from diagram_agent.advisor import build_advisor
from diagram_agent.diagram_pipeline import build_diagram_generation_loop
from diagram_agent.grounded_generation import build_grounded_diagram_pipeline
from diagram_agent.image_transcriber import build_image_transcriber
from diagram_agent.knowledge_connector import build_knowledge_connector_tool
from diagram_agent.multimodal_tool import MultimodalAgentTool
from diagram_agent.schemas import PlanTurnDecision, RouteDecision
from diagram_agent.validate import is_validation_failure

CLASSIFIER_MODEL = LiteLlm(model="ollama_chat/gemma3:12b")
RESPONDER_MODEL = LiteLlm(model="ollama_chat/gemma3:12b")

_VALID_FORMATS = {"mermaid", "drawio"}
_FORMAT_ALIASES = {"draw.io": "drawio", "xml": "drawio"}


def normalize_format(raw: str | None) -> str:
    """Maps whatever the classifier emitted to a supported format, defaulting to drawio."""
    if not raw:
        return "drawio"
    normalized = _FORMAT_ALIASES.get(raw.strip().lower(), raw.strip().lower())
    return normalized if normalized in _VALID_FORMATS else "drawio"


def _as_dict(value: Any) -> dict:
    """State may hold a validated dict or a pydantic model depending on ADK internals."""
    if value is None:
        return {}
    if hasattr(value, "model_dump"):
        return value.model_dump()
    return dict(value)


def _content_text(content) -> str:
    if content is None or not getattr(content, "parts", None):
        return ""
    return "".join(p.text or "" for p in content.parts if getattr(p, "text", None))


def _image_parts(content) -> list:
    """Binary parts (e.g. a pasted PNG) from the user's turn, to be forwarded
    to the diagram pipeline -- observed live: without this, 'replicate this
    diagram' + image reached Generate as text only and it hallucinated."""
    if content is None or not getattr(content, "parts", None):
        return []
    return [p for p in content.parts if getattr(p, "inline_data", None)]


def _model_event(author: str, text: str, actions: EventActions | None = None) -> Event:
    return Event(
        author=author,
        content=Content(role="model", parts=[Part(text=text)]),
        actions=actions or EventActions(),
    )


_DIAGRAM_LINE_MARKERS = (
    # Mermaid
    "sequencediagram",
    "participant ",
    "actor ",
    "box ",
    "note over",
    "note right",
    "note left",
    "loop ",
    "alt ",
    "opt ",
    # Draw.io XML
    "<mx",
    "</mx",
    "<root",
    "</root",
    # Graphviz DOT (observed live: the responder rendered its own digraph)
    "digraph",
    "graph ",
    "subgraph",
    "node[",
    "node [",
    "edge[",
    "edge [",
    "style=",
    "style =",
)

# A line of source in any of the languages models have leaked so far:
# DOT node/attr statements end in ; { or }, arrows connect node ids.
_CODE_LINE_RE = re.compile(r"(->)|([;{}]\s*$)|(^\s*[\w-]+\s*\[.*\]\s*;?\s*$)")


def _strip_diagram_source(text: str, diagram: str | None) -> str:
    """Removes diagram source the responder model may have pasted despite its
    instruction -- observed live in mermaid, and later as a self-invented
    Graphviz digraph. Code-enforced so the guarantee doesn't depend on the
    model, and generic so a new leak language doesn't defeat it.
    """
    if diagram and diagram.strip():
        text = text.replace(diagram.strip(), "")
    # Drop fenced code blocks; slicing [::2] keeps only outside-fence chunks,
    # which also swallows an unterminated trailing fence.
    text = "\n".join(text.split("```")[::2])
    kept = []
    for line in text.splitlines():
        s = line.strip().lower()
        if s and (
            s == "end"
            or s.startswith(_DIAGRAM_LINE_MARKERS)
            or _CODE_LINE_RE.search(s)
        ):
            continue
        kept.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()


# --------------------------------------------------------------------------
# Classifiers: the AI half of routing. Typed output, few-shot per recipe --
# the old prose-recipe instruction had zero examples for the fuzziest
# decision in the system.
# --------------------------------------------------------------------------


def _route_instruction(ctx: ReadonlyContext) -> str:
    has_diagram = bool(ctx.state.get(state_keys.CURRENT_DIAGRAM))
    diagram_note = (
        "A diagram HAS already been produced in this conversation, so a "
        "change to 'the diagram' is an edit (diagram_inline)."
        if has_diagram
        else "No diagram exists yet in this conversation."
    )
    return f"""
You are the router of an agentic diagramming system. Classify ONLY the latest
user message (using the conversation so far for context) into exactly one
recipe, and reply with a single JSON object -- no prose, no code fences.

Recipes:
- "knowledge_question": a factual question about a system/project, to be
  answered from the company knowledge base. Not a request for a diagram.
- "diagram_from_knowledge": a diagram request that names an external
  project/system by reference WITHOUT describing its components inline --
  its architecture must be looked up first.
- "diagram_inline": a diagram request that describes the components inline,
  OR any edit to the diagram already produced in this conversation.
- "architecture_discussion": the user wants to discuss, evaluate, or get
  improvement/modernization ideas -- an invitation to advise, not a direct
  edit instruction.

Fields:
- "request": the user's ask restated as ONE fully self-contained instruction
  or question. Resolve every pronoun ("it", "that service") against the
  conversation, because the recipe handler will not see this conversation --
  only the request you write.
- "format": "mermaid" if the user asked for mermaid or a sequence diagram,
  "drawio" if they asked for draw.io / XML, null if they did not say.

{diagram_note}

Examples:

User: What does payments-api talk to?
{{"recipe": "knowledge_question", "request": "What does payments-api talk to?", "format": null}}

User (after discussing order-service): what database does it use?
{{"recipe": "knowledge_question", "request": "What database does order-service use?", "format": null}}

User: Generate a diagram for Project 1
{{"recipe": "diagram_from_knowledge", "request": "Generate a diagram of Project 1's architecture.", "format": null}}

User: Draw a sequence diagram: the web app calls the api, the api reads the db
{{"recipe": "diagram_inline", "request": "Draw a diagram where the web app calls the api and the api reads the db.", "format": "mermaid"}}

User (a diagram already exists): Replace RabbitMQ with Amazon SQS
{{"recipe": "diagram_inline", "request": "In the current diagram, replace the RabbitMQ queue with Amazon SQS.", "format": null}}

User: How could we modernize this architecture with AWS managed services?
{{"recipe": "architecture_discussion", "request": "Discuss how this architecture could be modernized with AWS managed services.", "format": null}}
""".strip()


def build_route_classifier() -> Agent:
    return Agent(
        name="route_classifier",
        model=CLASSIFIER_MODEL,
        description="Classifies each user turn into one recipe, as typed JSON.",
        instruction=_route_instruction,
        generate_content_config=GenerateContentConfig(temperature=0),
        output_schema=RouteDecision,
        output_key=state_keys.ROUTE_DECISION,
    )


def _plan_instruction(ctx: ReadonlyContext) -> str:
    pending = ctx.state.get(state_keys.PENDING_CHANGE)
    pending_block = (
        f"The pending proposal awaiting their answer:\n{pending}"
        if pending
        else "No concrete proposal is pending yet -- the discussion is still open."
    )
    return f"""
A plan-mode discussion is active: an advisor proposed an architecture change
and the user is responding. Classify ONLY the latest user message, and reply
with a single JSON object -- no prose, no code fences.

{pending_block}

Actions:
- "approve": the message clearly consents to applying the pending proposal
  ("yes", "do it", "apply that", "go ahead"), or asks to retry applying it
  after a failed attempt ("try again", "retry").
- "decline": the message explicitly declines or drops it ("no", "never mind",
  "leave it as is").
- "refine": ANYTHING else -- pushback, a follow-up question, new information,
  a partial yes with changes. When in doubt, choose refine.

Fields:
- "request": for refine, the user's message restated as one self-contained
  message (resolve pronouns). It must be a RESTATEMENT of what the user
  said -- never your own idea, solution, or anything the user did not say.
  Empty string for approve/decline.

Examples:

User: yes, do it
{{"action": "approve", "request": ""}}

User: apply that please
{{"action": "approve", "request": ""}}

User (after the previous apply attempt failed): try again
{{"action": "approve", "request": ""}}

User: no, never mind
{{"action": "decline", "request": ""}}

User: what would that cost though?
{{"action": "refine", "request": "What would the proposed change cost?"}}

User: ok but use SQS instead of Pub/Sub
{{"action": "refine", "request": "Update the proposal to use Amazon SQS instead of Google Pub/Sub."}}
""".strip()


def build_plan_classifier() -> Agent:
    return Agent(
        name="plan_classifier",
        model=CLASSIFIER_MODEL,
        description="Classifies the user's answer to a pending plan-mode proposal, as typed JSON.",
        instruction=_plan_instruction,
        generate_content_config=GenerateContentConfig(temperature=0),
        output_schema=PlanTurnDecision,
        output_key=state_keys.PLAN_DECISION,
    )


# --------------------------------------------------------------------------
# Responder: AI-written summary after a successful diagram change, so the
# user never sees raw diagram source unless they ask for it.
# --------------------------------------------------------------------------


def _responder_instruction(ctx: ReadonlyContext) -> str:
    request = ctx.state.get(state_keys.ROUTED_REQUEST) or "the user's request"
    fmt = ctx.state.get(state_keys.CURRENT_FORMAT, "drawio")
    diagram = ctx.state.get(state_keys.CURRENT_DIAGRAM) or ""
    return (
        "A diagram change was just applied successfully.\n\n"
        f"The request that was applied: {request}\n\n"
        f"The resulting {fmt} diagram source:\n{diagram}\n\n"
        "In one or two sentences, tell the user what the diagram now shows "
        "or what changed. Plain language only -- no diagram source code, no "
        "code fences, no JSON."
    )


def build_responder() -> Agent:
    return Agent(
        name="respond",
        model=RESPONDER_MODEL,
        description="Summarizes a successful diagram change for the user in plain language.",
        instruction=_responder_instruction,
        generate_content_config=GenerateContentConfig(temperature=0),
    )


# --------------------------------------------------------------------------
# A2A loop prevention: this app can itself be called remotely (see
# diagram_agent/server.py), including by the knowledge agent it also calls
# out to (grounded_generation.py, advisor.py) -- an unguarded round trip
# would call straight back into whatever is already waiting on this request.
# --------------------------------------------------------------------------

_KNOWLEDGE_AGENT_CALLER_ID = "knowledge_agent"


def _detect_knowledge_agent_caller(callback_context):
    """before_agent_callback: lifts the A2A caller-identity flag into session
    state.

    The calling side (mock_knowledge_agent/diagram_connector.py) stamps
    request-level A2A metadata via RemoteA2aAgent's a2a_request_meta_provider.
    ADK surfaces that as run_config.custom_metadata["a2a_metadata"] on the
    InvocationContext -- but run_config does NOT survive the AgentTool
    boundary every diagram pipeline is invoked through (agent_tool.py's
    sub-runner builds a fresh Runner with no run_config), so it has to be
    copied into session state here, at the root agent, before any pipeline
    runs -- state is exactly what already crosses that boundary today (see
    IMAGE_INVENTORY, DRILLDOWN_COUNT).
    """
    run_config = getattr(callback_context._invocation_context, "run_config", None)
    a2a_metadata = (getattr(run_config, "custom_metadata", None) or {}).get(
        "a2a_metadata"
    ) or {}
    if a2a_metadata.get("caller_agent") == _KNOWLEDGE_AGENT_CALLER_ID:
        callback_context.state[state_keys.CALLER_IS_KNOWLEDGE_AGENT] = True
    return None


# --------------------------------------------------------------------------
# The Router: the code half. Recipes and the plan-mode override are `if`
# statements now, not prose rules a model can ignore.
# --------------------------------------------------------------------------


class RecipeRouter(BaseAgent):
    """Runs the right classifier, then dispatches its typed decision in code.

    Pipelines are invoked through AgentTool from code (the pattern the old
    apply_pending_change already used), so their internal Generate/Validate
    chatter never surfaces to the user -- only state deltas and the final
    result do. The classifiers, advisor, and responder run inline as
    sub-agents so they see the full conversation history.
    """

    route_classifier: Any = None
    plan_classifier: Any = None
    advisor: Any = None
    responder: Any = None
    knowledge_tool: Any = None
    inline_tool: Any = None
    grounded_tool: Any = None
    transcriber_tool: Any = None

    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
        # The plan-mode override is code now: while a discussion is active,
        # no other recipe is reachable, structurally.
        if ctx.session.state.get(state_keys.MODE) == "plan":
            async with aclosing(self.plan_classifier.run_async(ctx)) as agen:
                async for event in agen:
                    yield event
            decision = _as_dict(ctx.session.state.get(state_keys.PLAN_DECISION))
            async with aclosing(self._dispatch_plan(ctx, decision)) as agen:
                async for event in agen:
                    yield event
        else:
            async with aclosing(self.route_classifier.run_async(ctx)) as agen:
                async for event in agen:
                    yield event
            decision = _as_dict(ctx.session.state.get(state_keys.ROUTE_DECISION))
            async with aclosing(self._dispatch_main(ctx, decision)) as agen:
                async for event in agen:
                    yield event

    # -- dispatch ----------------------------------------------------------

    async def _dispatch_main(
        self, ctx: InvocationContext, decision: dict
    ) -> AsyncGenerator[Event, None]:
        recipe = decision.get("recipe") or "diagram_inline"
        request = (decision.get("request") or "").strip() or _content_text(
            ctx.user_content
        )

        if ctx.session.state.get(state_keys.CALLER_IS_KNOWLEDGE_AGENT):
            # Loop prevention: diagram_from_knowledge, knowledge_question, and
            # architecture_discussion all reach back into the knowledge agent
            # (grounded_generation.py, the knowledge_tool branch below,
            # advisor.py). diagram_inline is the only recipe that never does
            # -- inline_pipeline is built with no generate_tools
            # (build_orchestrator, below) -- and matches this caller's only
            # real use case: a diagram request with the info already inline.
            recipe = "diagram_inline"

        if recipe == "knowledge_question":
            actions = EventActions()
            tc = Context(ctx, event_actions=actions)
            answer = await self.knowledge_tool.run_async(
                args={"request": request}, tool_context=tc
            )
            yield _model_event(self.name, str(answer), actions)
            return

        if recipe == "architecture_discussion":
            actions = EventActions()
            Context(ctx, event_actions=actions).state[state_keys.MODE] = "plan"
            yield Event(author=self.name, actions=actions)
            async with aclosing(self._run_advisor(ctx)) as agen:
                async for event in agen:
                    yield event
            return

        # Diagram recipes. Format normalization is code, not a tool call the
        # model has to remember.
        fmt = normalize_format(
            decision.get("format") or ctx.session.state.get(state_keys.CURRENT_FORMAT)
        )
        actions = EventActions()
        Context(ctx, event_actions=actions).state[state_keys.CURRENT_FORMAT] = fmt
        yield Event(author=self.name, actions=actions)

        tool = (
            self.grounded_tool if recipe == "diagram_from_knowledge" else self.inline_tool
        )
        result_text, valid, pipeline_actions = await self._run_pipeline(
            ctx, tool, request
        )
        if valid:
            yield Event(author=self.name, actions=pipeline_actions)
            async with aclosing(self._run_responder(ctx)) as agen:
                async for event in agen:
                    yield event
        else:
            # The pipeline's after-callback already composed an honest
            # failure message (last-known-good diagram untouched).
            yield _model_event(self.name, result_text, pipeline_actions)

    async def _dispatch_plan(
        self, ctx: InvocationContext, decision: dict
    ) -> AsyncGenerator[Event, None]:
        action = decision.get("action") or "refine"
        pending = ctx.session.state.get(state_keys.PENDING_CHANGE)

        # Same loop prevention as _dispatch_main, belt-and-braces: a fresh
        # A2A session starts in MODE="idle" so this branch shouldn't normally
        # be reachable for this caller, but "refine" (and a bare "approve"
        # with nothing pending) falls through to the advisor below, which
        # holds its own knowledge connector tool (advisor.py:106).
        would_reach_advisor = action == "refine" or (action == "approve" and not pending)
        if ctx.session.state.get(state_keys.CALLER_IS_KNOWLEDGE_AGENT) and would_reach_advisor:
            yield _model_event(
                self.name,
                "Architecture discussion is not available for this caller.",
            )
            return

        if action == "approve" and pending:
            result_text, valid, pipeline_actions = await self._run_pipeline(
                ctx, self.inline_tool, pending
            )
            if valid:
                tc = Context(ctx, event_actions=pipeline_actions)
                tc.state[state_keys.MODE] = "idle"
                tc.state[state_keys.PENDING_CHANGE] = None
                yield Event(author=self.name, actions=pipeline_actions)
                async with aclosing(self._run_responder(ctx)) as agen:
                    async for event in agen:
                        yield event
            else:
                # A failed apply must NOT destroy the approved proposal:
                # keep it pending so the user can retry, refine, or decline.
                yield _model_event(
                    self.name,
                    result_text
                    + ' The proposal is still pending -- say "apply" to retry, '
                    "refine it, or decline it.",
                    pipeline_actions,
                )
            return

        if action == "decline":
            actions = EventActions()
            tc = Context(ctx, event_actions=actions)
            tc.state[state_keys.MODE] = "idle"
            tc.state[state_keys.PENDING_CHANGE] = None
            yield _model_event(
                self.name,
                "Okay -- discarded. The proposal was not applied and the "
                "diagram is unchanged.",
                actions,
            )
            return

        # refine -- or an "approve" with nothing pending, which can only be
        # answered by the advisor anyway.
        async with aclosing(self._run_advisor(ctx)) as agen:
            async for event in agen:
                yield event

    # -- seams -------------------------------------------------------------

    async def _run_pipeline(
        self, ctx: InvocationContext, tool: AgentTool, request: str
    ) -> tuple[str, bool, EventActions]:
        """Runs a diagram pipeline AgentTool from code; returns (text, valid, actions).

        When the user's turn carries an image, perception is split from
        serialization: the transcriber turns the image into an exhaustive
        component/edge/group inventory first, and Generate receives that
        inventory in the request text (plus the image itself for
        cross-checking) -- observed live that a single vision+serialize pass
        yields labels without edges or groups.
        """
        actions = EventActions()
        tc = Context(ctx, event_actions=actions)
        tc.state[state_keys.ROUTED_REQUEST] = request
        args: dict = {"request": request}
        attachments = _image_parts(ctx.user_content)
        inventory = ""
        if attachments:
            inventory = str(
                await self.transcriber_tool.run_async(
                    args={
                        "request": (
                            "Transcribe the attached diagram image into the "
                            "complete inventory, exactly as instructed."
                        ),
                        "attachments": list(attachments),
                    },
                    tool_context=tc,
                )
            ).strip()
            if inventory:
                args["request"] = (
                    f"{request}\n\n"
                    "The attached image is the source of truth. A "
                    "transcription of everything visible in it follows -- "
                    "reproduce EVERY component, EVERY edge, and EVERY group "
                    "it lists:\n"
                    f"{inventory}"
                )
            args["attachments"] = attachments
        # Stashed so Validate (and its code-enforced edge-count gate) can
        # check the candidate for completeness, not just syntax -- cleared to
        # None on turns with no image so a stale inventory from an earlier
        # turn never gets checked against an unrelated text-only edit.
        tc.state[state_keys.IMAGE_INVENTORY] = inventory or None
        result = await tool.run_async(args=args, tool_context=tc)
        valid = not is_validation_failure(
            tc.state.get(state_keys.VALIDATION_RESULT)
        )
        return str(result), valid, actions

    async def _run_responder(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
        """Runs the responder, but yields only a sanitized version of its text.

        The responder's raw events are not surfaced: its output is collected,
        any diagram source it pasted is stripped in code, and one clean event
        is emitted. If nothing survives sanitization, fall back to an honest
        code-composed confirmation.
        """
        texts: list[str] = []
        async with aclosing(self.responder.run_async(ctx)) as agen:
            async for event in agen:
                if getattr(event, "partial", False):
                    continue
                if event.content and event.content.parts:
                    texts.append(
                        "".join(
                            p.text or ""
                            for p in event.content.parts
                            if getattr(p, "text", None)
                        )
                    )
        raw = "\n".join(t for t in texts if t)
        diagram = ctx.session.state.get(state_keys.CURRENT_DIAGRAM)
        cleaned = _strip_diagram_source(raw, diagram)
        if not cleaned:
            request = (
                ctx.session.state.get(state_keys.ROUTED_REQUEST)
                or "the requested change"
            )
            cleaned = f"Done -- the diagram was updated with: {request}"
        yield _model_event(self.name, cleaned)

    async def _run_advisor(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
        """Runs the advisor inline, then commits its proposal (if any) in code.

        Only a non-null `proposal` touches pending_change -- a clarifying
        question or an explanation leaves the pending state exactly as it was.
        """
        async with aclosing(self.advisor.run_async(ctx)) as agen:
            async for event in agen:
                yield event

        outcome = _as_dict(ctx.session.state.get(state_keys.ADVISOR_OUTCOME))
        reply = (outcome.get("reply") or "").strip()
        proposal = outcome.get("proposal")

        actions = EventActions()
        tc = Context(ctx, event_actions=actions)
        if proposal:
            tc.state[state_keys.PENDING_CHANGE] = proposal
        if not reply:
            reply = (
                f"Proposed change: {proposal} -- confirm if you want it applied."
                if proposal
                else "I don't have a concrete proposal yet -- tell me more "
                "about what you'd like to improve."
            )
        yield _model_event(self.name, reply, actions)


def build_orchestrator() -> RecipeRouter:
    inline_pipeline = build_diagram_generation_loop()
    inline_pipeline.name = "generate_or_edit_diagram_inline"
    inline_pipeline.description = (
        "Generates a new diagram from an inline description, or edits the "
        "diagram already produced in this conversation. current_diagram in "
        "state must already reflect the diagram being edited, if any."
    )

    grounded_pipeline = build_grounded_diagram_pipeline()
    grounded_pipeline.name = "generate_diagram_grounded"
    grounded_pipeline.description = (
        "Generates a diagram for a system referenced by name/id -- looks up "
        "its architecture from the knowledge agent first, then diagrams it."
    )

    route_classifier = build_route_classifier()
    plan_classifier = build_plan_classifier()
    advisor = build_advisor()
    responder = build_responder()

    return RecipeRouter(
        name="orchestrator",
        description=(
            "Top-level entrypoint: classifies each turn with a typed AI "
            "decision, then dispatches to the right recipe in code."
        ),
        before_agent_callback=_detect_knowledge_agent_caller,
        sub_agents=[route_classifier, plan_classifier, advisor, responder],
        route_classifier=route_classifier,
        plan_classifier=plan_classifier,
        advisor=advisor,
        responder=responder,
        knowledge_tool=build_knowledge_connector_tool(),
        inline_tool=MultimodalAgentTool(agent=inline_pipeline),
        grounded_tool=MultimodalAgentTool(agent=grounded_pipeline),
        transcriber_tool=MultimodalAgentTool(agent=build_image_transcriber()),
    )
