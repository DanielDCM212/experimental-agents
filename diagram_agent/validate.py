"""Validator Agent (D3): judges the candidate from its own reasoning.

Deliberate design choice, made explicit in the architecture doc: no real
parser is called anywhere in this loop. "Always valid" is therefore
best-effort, not guaranteed -- the only hard-enforced pieces are the
LoopAgent's retry bound and the last-known-good fallback, both plain code.
"""

import logging
from collections.abc import AsyncGenerator

from google.adk.agents import Agent, BaseAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.agents.readonly_context import ReadonlyContext
from google.adk.events import Event, EventActions
from google.adk.models.lite_llm import LiteLlm
from google.genai.types import GenerateContentConfig

from diagram_agent import state_keys
from diagram_agent.schemas import ValidationResult

logger = logging.getLogger("diagram_agent.validate")

VALIDATE_MODEL = LiteLlm(model="ollama_chat/llama3.1:8b")

MERMAID_CALIBRATION = """
Calibration examples for judging Mermaid sequence diagrams.

VALID:
sequenceDiagram
    actor User
    participant Web as checkout-web
    User->>Web: submit payment
    Web-->>User: confirmation

INVALID -- an `alt` block opened but never closed with `end`:
sequenceDiagram
    User->>Web: submit
    alt success
        Web-->>User: ok
    Web-->>User: this line is unreachable, the alt block was never closed

INVALID -- diagram body with no `sequenceDiagram` header:
    User->>Web: submit payment
    Web-->>User: confirmation

VALID -- participants grouped into a labeled box:
sequenceDiagram
    participant Mobile as mobile-app
    box AWS
        participant Api as api-gateway
        participant Auth as cognito-user-pool
    end
    Mobile->>Api: request
    Api->>Auth: validate

INVALID -- a `box` opened but never closed with `end`:
sequenceDiagram
    box AWS
        participant Api as api-gateway
    Api->>Api: noop
""".strip()

DRAWIO_CALIBRATION = """
Calibration examples for judging Draw.io mxGraphModel XML.

VALID:
<mxGraphModel>
  <root>
    <mxCell id="0" />
    <mxCell id="1" parent="0" />
    <mxCell id="checkout-web" value="checkout-web" style="rounded=1;" vertex="1" parent="1">
      <mxGeometry x="40" y="40" width="160" height="60" as="geometry" />
    </mxCell>
    <mxCell id="payments-api" value="payments-api" style="rounded=1;" vertex="1" parent="1">
      <mxGeometry x="280" y="40" width="160" height="60" as="geometry" />
    </mxCell>
    <mxCell id="e1" edge="1" parent="1" source="checkout-web" target="payments-api">
      <mxGeometry relative="1" as="geometry" />
    </mxCell>
  </root>
</mxGraphModel>

INVALID -- edge targets an id that is never defined as a node anywhere in the document:
<mxGraphModel>
  <root>
    <mxCell id="0" />
    <mxCell id="1" parent="0" />
    <mxCell id="checkout-web" value="checkout-web" vertex="1" parent="1">
      <mxGeometry x="40" y="40" width="160" height="60" as="geometry" />
    </mxCell>
    <mxCell id="e1" edge="1" parent="1" source="checkout-web" target="payments-api">
      <mxGeometry relative="1" as="geometry" />
    </mxCell>
  </root>
</mxGraphModel>

INVALID -- malformed XML, unclosed <mxCell> tag:
<mxGraphModel>
  <root>
    <mxCell id="0" />
    <mxCell id="1" parent="0" />
    <mxCell id="checkout-web" value="checkout-web" vertex="1" parent="1">
      <mxGeometry x="40" y="40" width="160" height="60" as="geometry" />
  </root>
</mxGraphModel>

VALID -- a node grouped inside a labeled container:
<mxGraphModel>
  <root>
    <mxCell id="0" />
    <mxCell id="1" parent="0" />
    <mxCell id="aws-cluster" value="AWS" style="rounded=0;" vertex="1" parent="1">
      <mxGeometry x="40" y="40" width="300" height="200" as="geometry" />
    </mxCell>
    <mxCell id="api-gateway" value="api-gateway" vertex="1" parent="aws-cluster">
      <mxGeometry x="20" y="40" width="160" height="60" as="geometry" />
    </mxCell>
  </root>
</mxGraphModel>

INVALID -- a node's parent references a container id that is never defined:
<mxGraphModel>
  <root>
    <mxCell id="0" />
    <mxCell id="1" parent="0" />
    <mxCell id="api-gateway" value="api-gateway" vertex="1" parent="aws-cluster">
      <mxGeometry x="20" y="40" width="160" height="60" as="geometry" />
    </mxCell>
  </root>
</mxGraphModel>
""".strip()

_CALIBRATIONS = {
    "mermaid": MERMAID_CALIBRATION,
    "drawio": DRAWIO_CALIBRATION,
}


def _build_instruction(ctx: ReadonlyContext) -> str:
    fmt = ctx.state.get(state_keys.CURRENT_FORMAT, "drawio")
    calibration = _CALIBRATIONS.get(fmt, DRAWIO_CALIBRATION)
    candidate = ctx.state.get(state_keys.GENERATED_CANDIDATE, "")

    return "\n\n".join([
        f"You judge whether {fmt} diagram source text is syntactically valid. "
        "You do not have a real parser -- reason about the syntax carefully "
        "against the calibration examples below, the same way an experienced "
        "engineer would proofread it.",
        calibration,
        "Candidate to judge:\n" + candidate,
        "Report every syntax problem you find. If genuinely nothing is wrong, "
        "return valid=true with an empty errors list.",
    ])


def build_validator_agent(name: str = "validate") -> Agent:
    return Agent(
        name=name,
        model=VALIDATE_MODEL,
        description="Judges whether Generate's candidate diagram text is syntactically valid.",
        instruction=_build_instruction,
        generate_content_config=GenerateContentConfig(temperature=0),
        output_schema=ValidationResult,
        output_key=state_keys.VALIDATION_RESULT,
    )


class LoopExitGate(BaseAgent):
    """Reads the Validator's judgment and ends the LoopAgent early on success.

    Plain code, deliberately: this is loop-control plumbing, not diagram
    judgment, so it stays a hard guarantee even though validation itself
    (validate.py, above) is heuristic.
    """

    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
        result = ctx.session.state.get(state_keys.VALIDATION_RESULT) or {}
        is_valid = bool(result.get("valid"))
        fmt = ctx.session.state.get(state_keys.CURRENT_FORMAT, "unknown")
        attempt = ctx.session.state.get(state_keys.REPAIR_ATTEMPTS, 0) + 1
        ctx.session.state[state_keys.REPAIR_ATTEMPTS] = attempt

        # Phase 8 (D3 hardening): repair-rate visibility per format -- how
        # often validation fails on the first attempt is the metric worth
        # watching once this runs against a real model, per the doc's open
        # questions.
        logger.info(
            "validation attempt=%d format=%s valid=%s errors=%d",
            attempt, fmt, is_valid, len(result.get("errors", [])),
        )

        yield Event(
            author=self.name,
            actions=EventActions(escalate=is_valid),
        )
