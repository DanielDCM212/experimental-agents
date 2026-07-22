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
