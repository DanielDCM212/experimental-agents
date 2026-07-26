"""Generate (D2/D3): writes diagram source text directly. No renderer, no IR.

Determinism levers live here: temperature 0, fixed few-shot syntax examples,
edit-in-place (the current diagram is fed back in in state rather than
regenerating from a blank prompt), and repair-on-error (the Validator's
stated errors plus the failed candidate are fed back in on retry).
"""

from google.adk.agents import Agent
from google.adk.agents.readonly_context import ReadonlyContext
from google.adk.models.lite_llm import LiteLlm
from google.genai.types import Content, GenerateContentConfig, Part

from diagram_agent import state_keys
from diagram_agent.extract import extract_diagram_source

GENERATE_MODEL = LiteLlm(model="ollama_chat/gemma3:12b")

MERMAID_SYNTAX_GUIDE = """
Target syntax: Mermaid sequence diagrams. Follow this style exactly.

Example -- a simple request/response flow:
sequenceDiagram
    actor User
    participant Web as checkout-web
    participant Pay as payments-api
    User->>Web: submit payment
    Web->>Pay: POST /charge
    Pay-->>Web: charge result
    Web-->>User: order confirmation

Example -- with a loop and a note:
sequenceDiagram
    participant Order as order-service
    participant Queue as notifications-queue
    Order->>Queue: publish OrderPlaced
    Note over Queue: async, decoupled from the request
    loop until delivered
        Queue->>Queue: retry email send
    end

Example -- grouping participants into labeled clusters (note: ALL declarations,
boxed or not, come BEFORE the first message line):
sequenceDiagram
    participant Web as checkout-web
    box internal-network
        participant Order as order-service
        participant Bill as billing-service
    end
    box data-layer
        participant Db as orders-db
    end
    Web->>Order: place order
    Order->>Bill: charge customer
    Order->>Db: save order

Rules:
- Start with `sequenceDiagram` on its own line.
- Declare participants with `participant X as Label` (or `actor` for a human).
- Use `->>` for a call, `-->>` for a return/response.
- To visually cluster a set of participants under a shared label (e.g. a
  cloud provider, a network boundary), wrap their `participant` lines in
  `box <label>` ... `end`. Boxes cannot be nested.
- Box structure is strict:
  * A box contains ONLY `participant`/`actor` lines -- never message arrows,
    never anything else.
  * Every participant is declared EXACTLY ONCE in the whole diagram: either
    inside exactly one box, or outside all boxes. Declaring the same
    participant twice -- or in two different boxes -- is an error. To move a
    participant into a box, MOVE its one declaration line there; never add a
    second declaration.
  * All declarations, boxed groups included, appear together at the top,
    BEFORE the first message line. Never append a box after messages.
  * Every `box` is closed by exactly one matching `end`.
- The examples above illustrate SYNTAX only. Never copy their participant
  names, labels, or group labels into your output. Only create a box when
  the request, the background knowledge you were given, or an attached
  image/its transcription mentions a grouping -- a cloud provider, a network
  boundary, a team. Groups drawn in an attached image count as explicitly
  requested. If no grouping is mentioned anywhere, declare all participants
  without any box.
- If the request contains a transcription of an attached image, that
  transcription is the source of truth: reproduce EVERY component, EVERY
  edge, and EVERY group it lists -- omitting any of them is an error.
  Reproduce ONLY the edges it lists: never add a message/arrow between two
  participants that the transcription does not explicitly state, even if
  it would seem like a natural or expected connection -- an invented edge
  is exactly as wrong as a dropped one.
- Output ONLY the diagram code. No markdown code fences, no commentary before or after.
""".strip()

DRAWIO_SYNTAX_GUIDE = """
Target syntax: Draw.io mxGraphModel XML. Follow this structure exactly.

Example -- two nodes and one edge:
<mxGraphModel dx="800" dy="600" grid="1" gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" fold="1" page="1" pageScale="1" pageWidth="850" pageHeight="1100" math="0" shadow="0">
  <root>
    <mxCell id="0" />
    <mxCell id="1" parent="0" />
    <mxCell id="checkout-web" value="checkout-web" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#dae8fc;" vertex="1" parent="1">
      <mxGeometry x="40" y="40" width="160" height="60" as="geometry" />
    </mxCell>
    <mxCell id="payments-api" value="payments-api" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#d5e8d4;" vertex="1" parent="1">
      <mxGeometry x="280" y="40" width="160" height="60" as="geometry" />
    </mxCell>
    <mxCell id="e1" style="edgeStyle=orthogonalEdgeStyle;html=1;" edge="1" parent="1" source="checkout-web" target="payments-api">
      <mxGeometry relative="1" as="geometry" />
    </mxCell>
  </root>
</mxGraphModel>

Example -- grouping nodes into a labeled cluster (container):
    <mxCell id="backend-cluster" value="internal-network" style="rounded=0;whiteSpace=wrap;html=1;fillColor=#f5f5f5;verticalAlign=top;" vertex="1" parent="1">
      <mxGeometry x="40" y="200" width="440" height="220" as="geometry" />
    </mxCell>
    <mxCell id="order-service" value="order-service" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#d5e8d4;" vertex="1" parent="backend-cluster">
      <mxGeometry x="20" y="40" width="160" height="60" as="geometry" />
    </mxCell>

Rules:
- Exactly one <mxGraphModel> containing <root> with the two required base
  cells id="0" and id="1" (parent="0") present, in that order.
- Every node is an <mxCell vertex="1" parent="1"> with a nested
  <mxGeometry ... as="geometry" />, given a stable id derived from its own
  name (not a random id) so the same node keeps the same id across edits.
- Every edge is an <mxCell edge="1" parent="1" source="<id>" target="<id>">
  whose source/target reference ids that exist elsewhere in the same
  document, plus a <mxGeometry relative="1" as="geometry" />.
- To visually cluster a set of nodes under a shared label (e.g. a cloud
  provider, a network boundary), add one extra <mxCell vertex="1" parent="1">
  as the container -- styled as a plain rectangle (e.g.
  `fillColor=#f5f5f5;verticalAlign=top;`), sized to enclose its members --
  then set each member node's `parent` attribute to the container's id
  instead of `"1"`. A member's <mxGeometry> x/y then become relative to the
  container's own top-left corner, not the page. Edges still reference node
  ids directly and never target a container id, regardless of which
  container either endpoint sits in.
- The examples above illustrate SYNTAX only. Never copy their node names,
  labels, or container labels into your output. Only create a container when
  the request, the background knowledge you were given, or an attached
  image/its transcription mentions a grouping -- a cloud provider, a network
  boundary, a team. Groups drawn in an attached image count as explicitly
  requested. If no grouping is mentioned anywhere, keep every node parented
  to "1" with no container.
- If the request contains a transcription of an attached image, that
  transcription is the source of truth: reproduce EVERY component, EVERY
  edge, and EVERY group it lists -- omitting any of them is an error.
  Reproduce ONLY the edges it lists: never add an <mxCell edge="1"> between
  two nodes that the transcription does not explicitly state, even if it
  would seem like a natural or expected connection -- an invented edge is
  exactly as wrong as a dropped one.
- Output ONLY the XML. No markdown code fences, no commentary before or after.
""".strip()

_SYNTAX_GUIDES = {
    "mermaid": MERMAID_SYNTAX_GUIDE,
    "drawio": DRAWIO_SYNTAX_GUIDE,
}


def _build_instruction(ctx: ReadonlyContext) -> str:
    fmt = ctx.state.get(state_keys.CURRENT_FORMAT, "drawio")
    guide = _SYNTAX_GUIDES.get(fmt, DRAWIO_SYNTAX_GUIDE)

    parts = [
        "You write diagram source code directly. You never write prose, only diagram syntax.",
        guide,
    ]

    grounding = ctx.state.get(state_keys.GROUNDING_CONTEXT)
    if grounding:
        parts.append(f"Background knowledge you gathered about the system:\n{grounding}")

    current = ctx.state.get(state_keys.CURRENT_DIAGRAM)
    if current:
        parts.append(
            "You are EDITING an existing diagram, not starting fresh. Preserve "
            "everything not affected by the requested change.\n\n"
            "Before writing the edit, break the request into its discrete "
            "asks -- a single request often bundles several at once:\n"
            "- ADD: a new component or relationship that doesn't exist yet.\n"
            "- REMOVE: a component or relationship that should disappear.\n"
            "- RENAME/SWAP: a component moving to a different technology "
            "(e.g. \"replace Postgres with Amazon Aurora PostgreSQL\").\n"
            "- REGROUP: components that should be visually clustered "
            "together (e.g. \"put the AWS-managed pieces in their own "
            "group\").\n"
            "List them to yourself, then apply every one you found -- a "
            "request with four asks needs four changes reflected in the "
            "output, not just the first or the easiest. This breakdown is "
            "private reasoning: NEVER write the list, ADD:/REMOVE:/RENAME: "
            "labels, notes, or any other commentary into your output -- the "
            "output stays pure diagram syntax from the first line to the "
            "last.\n\n"
            "Rules for specific kinds of changes:\n"
            "- RENAME/SWAP: use the EXACT product name stated in the "
            "request, never a similar or adjacent one (e.g. if the request "
            "says \"Aurora\", do not write \"RDS\" -- Aurora and RDS are "
            "different services, even though both are Postgres-compatible). "
            "Rename BOTH the short id/alias AND the descriptive label "
            "together -- never leave a new id paired with an old label (an "
            "id of `Aurora` next to a label still reading "
            "`postgres-database` is wrong; the label must become something "
            "like `aurora-postgres-database`).\n"
            "- REGROUP: use the clustering construct shown in the syntax "
            "guide above (`box`/`end` for Mermaid, a container cell for "
            "Draw.io) rather than inventing another way to imply "
            "membership, e.g. through naming or comments alone.\n\n"
            f"Current diagram:\n{current}"
        )

    validation = ctx.state.get(state_keys.VALIDATION_RESULT)
    if validation and not validation.get("valid", True):
        prior = ctx.state.get(state_keys.GENERATED_CANDIDATE, "")
        err_lines = "\n".join(f"- {e['message']}" for e in validation.get("errors", []))
        parts.append(
            "Your previous attempt failed validation. Fix ONLY the issues listed "
            "below, keep everything else the same. Output ONLY the corrected "
            "diagram: never list, label, or describe the fixes you made -- no "
            "'fixed errors' notes, no headers, no placeholders. Your entire "
            "output must be diagram syntax from the first line to the last.\n\n"
            f"Previous attempt:\n{prior}\n\nErrors:\n{err_lines}"
        )

    return "\n\n".join(parts)


def _clean_candidate_after_model(callback_context, llm_response):
    """after_model_callback: code-enforced extraction of pure diagram source.

    The model has been observed wrapping candidates in prose (fences,
    'sequenceDiagram:' pseudo-headers, trailing 'fixed errors:' narration)
    that the AI validator does not reliably reject. Rewriting the response
    here means output_key stores an already-clean GENERATED_CANDIDATE, so the
    validator judges -- and the pipeline commits -- code only.

    Passes through untouched: partial/streaming chunks, responses carrying
    function calls (Generate holds the knowledge connector in the grounded
    recipe), responses with no text, and text where no plausible diagram is
    found (extraction never invents validity -- the validator sees the raw
    output and fails it).
    """
    if getattr(llm_response, "partial", False):
        return None
    content = getattr(llm_response, "content", None)
    if not content or not content.parts:
        return None
    if any(getattr(p, "function_call", None) for p in content.parts):
        return None
    text = "".join(
        p.text or ""
        for p in content.parts
        if getattr(p, "text", None) and not getattr(p, "thought", None)
    )
    if not text.strip():
        return None
    fmt = callback_context.state.get(state_keys.CURRENT_FORMAT, "drawio")
    cleaned = extract_diagram_source(text, fmt)
    if cleaned == text:
        return None
    llm_response.content = Content(role="model", parts=[Part(text=cleaned)])
    return llm_response


def _escalate_temperature_on_retry(callback_context, llm_request):
    """before_model_callback: gives repair retries room to actually change
    their answer.

    The first attempt (repair_attempts == 0, set by
    diagram_pipeline._before_agent_check_cache) stays at the agent's
    temperature=0 default -- deterministic, reproducible, matches every
    other agent in this system. But a retry sees a prompt that only differs
    by the appended error message (generate.py:_build_instruction), and at
    temperature 0 a small model can reproduce close to the same mistake
    instead of exploring a fix, silently burning the repair loop's bounded
    budget (MAX_REPAIR_ITERATIONS in diagram_pipeline.py) without progress.
    Escalating temperature only on retries -- capped well below "creative"
    -- gives later attempts a chance to diverge from a stuck first answer.
    """
    attempts = callback_context.state.get(state_keys.REPAIR_ATTEMPTS, 0)
    if attempts <= 0:
        return None
    llm_request.config.temperature = min(0.2 * attempts, 0.4)
    return None


def build_generate_agent(name: str = "generate", tools: list | None = None) -> Agent:
    """`tools` lets Phase 5 hand this agent the Knowledge Connector for live drill-down."""
    return Agent(
        name=name,
        model=GENERATE_MODEL,
        description="Writes Draw.io XML or Mermaid diagram text directly, from the current request and state.",
        instruction=_build_instruction,
        tools=tools or [],
        generate_content_config=GenerateContentConfig(temperature=0),
        before_model_callback=_escalate_temperature_on_retry,
        after_model_callback=_clean_candidate_after_model,
        output_key=state_keys.GENERATED_CANDIDATE,
    )
