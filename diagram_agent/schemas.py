from typing import Literal

from pydantic import BaseModel, Field


class ValidationError(BaseModel):
    message: str
    severity: Literal["fatal", "warning"]


class ValidationResult(BaseModel):
    """Structured judgment from the Validator Agent (D3).

    The judgment itself is the model's own reasoning, not a real parser --
    but the *shape* of the answer is still typed, so the loop-exit gate and
    the repair step can act on it in code rather than re-parsing prose.
    """

    valid: bool
    errors: list[ValidationError] = Field(default_factory=list)


class RouteDecision(BaseModel):
    """The route classifier's typed verdict for one user turn (outside plan mode).

    Same principle as ValidationResult: the *decision* is the model's, but its
    shape is typed so the Router can dispatch in code instead of trusting the
    model to follow prose recipes.
    """

    recipe: Literal[
        "knowledge_question",
        "diagram_from_knowledge",
        "diagram_inline",
        "architecture_discussion",
    ]
    request: str = Field(
        description=(
            "The user's ask restated as one fully self-contained instruction "
            "or question, with every pronoun resolved against the conversation."
        )
    )
    format: Literal["mermaid", "drawio"] | None = Field(
        default=None,
        description="Diagram format the user asked for, or null if they didn't say.",
    )


class PlanTurnDecision(BaseModel):
    """The plan-mode classifier's typed verdict: how the user answered a pending proposal."""

    action: Literal["approve", "decline", "refine"]
    request: str = Field(
        default="",
        description=(
            "For refine: the user's follow-up restated as one self-contained "
            "message. Empty for approve/decline."
        ),
    )


class AdvisorTurn(BaseModel):
    """Advisor's structured turn (D4): the reply the user sees, plus -- only when
    one actually exists -- the concrete proposal awaiting confirmation.

    Separating the two fixes the old output_key capture problem, where a
    clarifying question or an aside became state.pending_change verbatim and
    could later be "applied" as if it were an edit request.
    """

    reply: str = Field(description="What to say to the user, in plain language.")
    proposal: str | None = Field(
        default=None,
        description=(
            "Only when the reply proposes one concrete change awaiting the "
            "user's confirmation: that change as one complete, self-contained "
            "instruction a diagram editor could apply without seeing this "
            "discussion. Otherwise null."
        ),
    )
