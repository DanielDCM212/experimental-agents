"""Session state key constants -- see §2/§3 of the architecture doc."""

CURRENT_FORMAT = "current_format"        # "mermaid" | "drawio", set by the recipe before Generate runs
CURRENT_DIAGRAM = "current_diagram"      # last VALID diagram text (source of truth for edits, D2)
GENERATED_CANDIDATE = "generated_candidate"  # Generate's latest (unvalidated) output
VALIDATION_RESULT = "validation_result"  # Validator Agent's typed judgment (D3)
REPAIR_ATTEMPTS = "repair_attempts"      # loop-local retry counter

MODE = "mode"                            # "idle" | "plan" (D4)
PENDING_CHANGE = "pending_change"        # Advisor's proposed change, awaiting "apply"

CALLER_IS_KNOWLEDGE_AGENT = "caller_is_knowledge_agent"  # set by
                                          # orchestrator._detect_knowledge_agent_caller
                                          # from A2A request metadata -- loop prevention,
                                          # since the knowledge agent itself can call this
                                          # app and must never be called back

GROUNDING_CONTEXT = "grounding_context"  # Ground step's broad-query answer (§5)

IMAGE_INVENTORY = "image_inventory"      # transcriber's component/edge/group inventory
                                          # for the image attached on the current turn --
                                          # None once no image is attached, so a stale
                                          # inventory from an earlier turn never leaks into
                                          # an unrelated text-only edit

DIAGRAM_CACHE = "diagram_cache"          # dict[input_hash] -> cached diagram text (D2)

ROUTE_DECISION = "route_decision"        # route classifier's typed verdict (RouteDecision)
PLAN_DECISION = "plan_decision"          # plan-mode classifier's typed verdict (PlanTurnDecision)
ADVISOR_OUTCOME = "advisor_outcome"      # Advisor's structured turn (AdvisorTurn)
ROUTED_REQUEST = "routed_request"        # self-contained request the Router last dispatched

CACHE_KEY = "_cache_key"                 # invocation-local: stashed for the after-callback
DRILLDOWN_COUNT = "_drilldown_count"     # invocation-local: Generate's live drill-down budget used
