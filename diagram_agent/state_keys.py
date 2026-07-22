"""Session state key constants -- see §2/§3 of the architecture doc."""

CURRENT_FORMAT = "current_format"        # "mermaid" | "drawio", set by the recipe before Generate runs
CURRENT_DIAGRAM = "current_diagram"      # last VALID diagram text (source of truth for edits, D2)
GENERATED_CANDIDATE = "generated_candidate"  # Generate's latest (unvalidated) output
VALIDATION_RESULT = "validation_result"  # Validator Agent's typed judgment (D3)
REPAIR_ATTEMPTS = "repair_attempts"      # loop-local retry counter

MODE = "mode"                            # "idle" | "plan" (D4)
PENDING_CHANGE = "pending_change"        # Advisor's proposed change, awaiting "apply"

GROUNDING_CONTEXT = "grounding_context"  # Ground step's broad-query answer (§5)

DIAGRAM_CACHE = "diagram_cache"          # dict[input_hash] -> cached diagram text (D2)
