"""Validator Agent (D3): judges the candidate from its own reasoning.

Deliberate design choice, made explicit in the architecture doc: no real
parser is called anywhere in this loop. "Always valid" is therefore
best-effort, not guaranteed -- the only hard-enforced pieces are the
LoopAgent's retry bound and the last-known-good fallback, both plain code.
"""

import logging
import re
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

VALIDATE_MODEL = LiteLlm(model="ollama_chat/gemma3:12b")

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
    inventory = ctx.state.get(state_keys.IMAGE_INVENTORY)

    parts = [
        f"You judge whether {fmt} diagram source text is syntactically valid. "
        "You do not have a real parser -- reason about the syntax carefully "
        "against the calibration examples below, the same way an experienced "
        "engineer would proofread it.",
        calibration,
    ]

    # Fidelity check: syntax-only judging was observed to pass candidates
    # that silently dropped edges from the source image -- the transcription
    # is the only place "what should be there" is written down, so without
    # it here the model has nothing to compare the candidate against.
    if inventory:
        parts.append(
            "This diagram was generated (or edited) from an attached image. "
            "Below is an exhaustive transcription of everything visible in "
            "it. Check the candidate against the transcription IN ADDITION "
            "to syntax: every component, edge, and group the transcription "
            "lists must appear in the candidate, AND the candidate must not "
            "contain any edge/message between two components whose "
            "connection is not listed in the transcription -- an invented "
            "edge is exactly as wrong as a missing one.\n\n"
            "Transcription of the source image:\n" + inventory
        )

    parts.append("Candidate to judge:\n" + candidate)

    report_rules = [
        "Report only REAL problems:",
        "- Every syntax error message MUST quote the exact offending line "
        "from the candidate, copied verbatim. If you cannot point to a "
        "specific line that breaks a rule, do not report the error.",
    ]
    if inventory:
        report_rules.append(
            "- Every fidelity error -- a component, edge, or group listed "
            "in the transcription but missing from the candidate, OR an "
            "edge/message present in the candidate that connects two "
            "components in a way the transcription does not list -- MUST "
            "name the exact item as written in the transcription (for an "
            "extra edge, name the two components it wrongly connects)."
        )
    report_rules.extend([
        "- Never report style or layout opinions as errors: whether a "
        "participant is inside a box, which box it is in, ordering "
        "preferences, naming choices -- none of these are errors as long as "
        "the syntax rules hold.",
        "- severity is \"fatal\" for problems that would break rendering, "
        + ("or for a missing or invented item vs. the transcription; " if inventory else "")
        + "use \"warning\" for anything less certain.",
        "- If genuinely nothing is wrong, or you are unsure whether "
        "something is wrong, return valid=true with an empty errors list -- "
        "a false alarm is worse than a miss here.",
    ])
    parts.append("\n".join(report_rules))

    return "\n\n".join(parts)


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


# Belt-and-braces completeness gate, counted in code rather than judged by
# the AI Validator (which only has the inventory above as best-effort
# guidance, not a hard rule): if the candidate's edge count doesn't match
# what the transcriber counted in the source image, something got dropped
# or invented during generation regardless of whether the AI Validator
# noticed. Counts, not identity-matching, deliberately -- matching
# transcribed labels against generated node ids/aliases is not reliable
# enough to gate on, but a count mismatch in either direction is
# unambiguous evidence something is wrong.
_MERMAID_ARROW_RE = re.compile(r"-{1,2}>{1,2}|-x|--x|-\)|--\)", re.IGNORECASE)
_DRAWIO_EDGE_RE = re.compile(r'<mxCell\b[^>]*\bedge="1"')


def _count_inventory_edges(inventory: str) -> int:
    """Counts lines under the transcriber's EDGES: section (image_transcriber.py)."""
    section = None
    count = 0
    for line in inventory.splitlines():
        s = line.strip()
        if not s:
            continue
        header = s.rstrip(":").upper()
        if header in {"COMPONENTS", "EDGES", "GROUPS", "NOTES"}:
            section = header
            continue
        if section == "EDGES":
            count += 1
    return count


def _count_candidate_edges(candidate: str, fmt: str) -> int:
    if fmt == "drawio":
        return len(_DRAWIO_EDGE_RE.findall(candidate))
    return sum(1 for line in candidate.splitlines() if _MERMAID_ARROW_RE.search(line))


def _apply_edge_count_gate(state, result: dict) -> dict:
    """Downgrades `result` to invalid if the candidate's edge count doesn't
    exactly match the source image's transcription -- too few means
    something was dropped, too many means something was invented. Returns
    `result` unchanged when there is no image this turn
    (state_keys.IMAGE_INVENTORY is None)."""
    inventory = state.get(state_keys.IMAGE_INVENTORY)
    if not inventory:
        return result

    fmt = state.get(state_keys.CURRENT_FORMAT, "drawio")
    candidate = state.get(state_keys.GENERATED_CANDIDATE, "")
    expected = _count_inventory_edges(inventory)
    actual = _count_candidate_edges(candidate, fmt)
    if actual == expected:
        return result

    result = dict(result)
    errors = list(result.get("errors") or [])
    direction = (
        "add every missing connection -- do not drop any"
        if actual < expected
        else "remove every connection that is not listed in the "
        "transcription -- do not invent any"
    )
    errors.append({
        "message": (
            f"The source image's transcription lists {expected} edges, but "
            f"the candidate diagram has {actual}. Re-examine the "
            f"transcription earlier in this conversation and {direction}."
        ),
        "severity": "fatal",
    })
    result["valid"] = False
    result["errors"] = errors
    return result


class LoopExitGate(BaseAgent):
    """Reads the Validator's judgment and ends the LoopAgent early on success.

    Plain code, deliberately: this is loop-control plumbing, not diagram
    judgment, so it stays a hard guarantee even though validation itself
    (validate.py, above) is heuristic. The edge-count gate applied here is
    the same principle extended to completeness: a deterministic count,
    not another AI judgment, is what actually forces a repair iteration.
    """

    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
        result = ctx.session.state.get(state_keys.VALIDATION_RESULT) or {}
        result = _apply_edge_count_gate(ctx.session.state, result)
        ctx.session.state[state_keys.VALIDATION_RESULT] = result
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
