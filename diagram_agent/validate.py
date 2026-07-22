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

VALID -- boxed and unboxed participants coexisting; a participant does NOT
have to be inside any box, and which box a participant belongs to is a layout
choice, never a syntax error:
sequenceDiagram
    participant Mobile as mobile-app
    box internal-network
        participant Api as api-gateway
    end
    participant Auth as auth-service
    participant Db as orders-db
    Mobile->>Api: request
    Api->>Auth: validate
    Auth->>Db: read session

INVALID -- a `box` opened but never closed with `end`:
sequenceDiagram
    box AWS
        participant Api as api-gateway
    Api->>Api: noop

INVALID -- the same participant is declared twice; a participant may be
declared exactly once, in at most one box:
sequenceDiagram
    participant Api as api-gateway
    box service-mesh
        participant Api as api-gateway
    end
    Api->>Api: noop

INVALID -- a `box` appears after the message lines, re-declaring existing
participants; all declarations (boxed or not) must come before the first
message:
sequenceDiagram
    participant Web as checkout-web
    participant Pay as payments-api
    Web->>Pay: POST /charge
    box internal-network
        participant Web as checkout-web
        participant Pay as payments-api
    end

INVALID -- a valid diagram body followed by prose commentary; the output must
contain ONLY diagram syntax, nothing before or after:
sequenceDiagram
    actor User
    participant Web as checkout-web
    User->>Web: submit payment

ADD: participant Web as checkout-web
Note that I also removed the unused service, let me know if you want it back!

INVALID -- a message line is not participant declaration syntax; `as` aliases
belong only on `participant`/`actor` lines:
sequenceDiagram
    participant Web as checkout-web
    Web->>Payments-Api as payments-api: POST /charge

INVALID -- diagram followed by a list of the fixes that were made; the output
must contain ONLY diagram syntax:
sequenceDiagram
    participant Web as checkout-web
    participant Db as orders-db
    Web->>Db: read order

fixed errors:
add postgres
rename redis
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

INVALID -- well-formed XML followed by prose commentary; the output must
contain ONLY the XML, nothing before or after:
<mxGraphModel>
  <root>
    <mxCell id="0" />
    <mxCell id="1" parent="0" />
    <mxCell id="checkout-web" value="checkout-web" vertex="1" parent="1">
      <mxGeometry x="40" y="40" width="160" height="60" as="geometry" />
    </mxCell>
  </root>
</mxGraphModel>
I also updated the label as you requested. Let me know if you'd like more changes!

INVALID -- well-formed XML followed by a list of the fixes that were made; the
output must contain ONLY the XML:
<mxGraphModel>
  <root>
    <mxCell id="0" />
    <mxCell id="1" parent="0" />
    <mxCell id="orders-db" value="orders-db" vertex="1" parent="1">
      <mxGeometry x="40" y="40" width="160" height="60" as="geometry" />
    </mxCell>
  </root>
</mxGraphModel>
fixed errors:
added the missing geometry element
renamed the database cell
""".strip()

_CALIBRATIONS = {
    "mermaid": MERMAID_CALIBRATION,
    "drawio": DRAWIO_CALIBRATION,
}


def is_validation_failure(result: dict | None) -> bool:
    """True only when validation should fail the pipeline.

    Severity-aware (observed live: the validator rejected valid diagrams over
    stylistic 'warnings'): only fatal errors fail. valid=false with nothing
    but warnings passes -- the judgment is heuristic, and with the
    last-known-good fallback in place a false fail costs more than a false
    pass. valid=false with no errors listed stays a failure, conservatively.
    """
    result = result or {}
    if result.get("valid"):
        return False
    errors = result.get("errors") or []
    if not errors:
        return True
    return any(e.get("severity") == "fatal" for e in errors)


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
        "Report only REAL syntax problems:\n"
        "- Every error message MUST quote the exact offending line from the "
        "candidate, copied verbatim. If you cannot point to a specific line "
        "that breaks a rule, do not report the error.\n"
        "- Never report style or layout opinions as errors: whether a "
        "participant is inside a box, which box it is in, ordering "
        "preferences, naming choices -- none of these are errors as long as "
        "the syntax rules hold.\n"
        "- severity is \"fatal\" only for problems that would break "
        "rendering; use \"warning\" for anything less certain.\n"
        "- If genuinely nothing is wrong, or you are unsure whether "
        "something is wrong, return valid=true with an empty errors list -- "
        "a false alarm is worse than a miss here.",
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
        is_valid = not is_validation_failure(result)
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
