"""Generate (D2/D3): writes diagram source text directly. No renderer, no IR.

Determinism levers live here: temperature 0, fixed few-shot syntax examples,
edit-in-place (the current diagram is fed back in in state rather than
regenerating from a blank prompt), and repair-on-error (the Validator's
stated errors plus the failed candidate are fed back in on retry).
"""

from google.adk.agents import Agent
from google.adk.agents.readonly_context import ReadonlyContext
from google.adk.models.lite_llm import LiteLlm
from google.genai.types import GenerateContentConfig

from diagram_agent import state_keys

GENERATE_MODEL = LiteLlm(model="ollama_chat/llama3.1:8b")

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

Example -- grouping participants into a labeled cluster:
sequenceDiagram
    participant Mobile as mobile-app
    box AWS
        participant Api as api-gateway
        participant Auth as cognito-user-pool
    end
    Mobile->>Api: request
    Api->>Auth: validate

Rules:
- Start with `sequenceDiagram` on its own line.
- Declare participants with `participant X as Label` (or `actor` for a human).
- Use `->>` for a call, `-->>` for a return/response.
- To visually cluster a set of participants under a shared label (e.g. a
  cloud provider, a network boundary), wrap their `participant` lines in
  `box <label>` ... `end`. Every participant referenced anywhere in the
  diagram must still be declared exactly once, whether inside a box or not.
  Boxes cannot be nested.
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
    <mxCell id="aws-cluster" value="AWS" style="rounded=0;whiteSpace=wrap;html=1;fillColor=#f5f5f5;verticalAlign=top;" vertex="1" parent="1">
      <mxGeometry x="40" y="200" width="440" height="220" as="geometry" />
    </mxCell>
    <mxCell id="api-gateway" value="api-gateway" style="rounded=1;whiteSpace=wrap;html=1;fillColor=#d5e8d4;" vertex="1" parent="aws-cluster">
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
            "output, not just the first or the easiest.\n\n"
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
            "below, keep everything else the same.\n\n"
            f"Previous attempt:\n{prior}\n\nErrors:\n{err_lines}"
        )

    return "\n\n".join(parts)


def build_generate_agent(name: str = "generate", tools: list | None = None) -> Agent:
    """`tools` lets Phase 5 hand this agent the Knowledge Connector for live drill-down."""
    return Agent(
        name=name,
        model=GENERATE_MODEL,
        description="Writes Draw.io XML or Mermaid diagram text directly, from the current request and state.",
        instruction=_build_instruction,
        tools=tools or [],
        generate_content_config=GenerateContentConfig(temperature=0),
        output_key=state_keys.GENERATED_CANDIDATE,
    )
