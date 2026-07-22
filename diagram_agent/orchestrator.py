"""Orchestrator (§2/§4): a coordinator LlmAgent holding every capability as
an AgentTool, classifying each turn into a fixed recipe and dispatching --
never improvising an open-ended sequence of steps. AgentTool (not sub_agents
transfer) is deliberate: a single turn can span capabilities (look something
up, then diagram it), and AgentTool lets the Orchestrator stay in control and
chain calls, where a transfer would hand control away permanently.
"""

from google.adk.agents import Agent
from google.adk.models.lite_llm import LiteLlm
from google.adk.tools.agent_tool import AgentTool
from google.adk.tools.tool_context import ToolContext
from google.genai.types import GenerateContentConfig

from diagram_agent import state_keys
from diagram_agent.advisor import build_advisor
from diagram_agent.diagram_pipeline import build_diagram_generation_loop
from diagram_agent.grounded_generation import build_grounded_diagram_pipeline
from diagram_agent.knowledge_connector import build_knowledge_connector_tool

ORCHESTRATOR_MODEL = LiteLlm(model="ollama_chat/llama3.1:8b")

_VALID_FORMATS = {"mermaid", "drawio"}
_FORMAT_ALIASES = {"draw.io": "drawio", "xml": "drawio"}


def set_diagram_format(format: str, tool_context: ToolContext) -> str:
    """Sets the target diagram output format before generating or editing a diagram.

    Args:
        format: Either "mermaid" or "drawio". Default to "drawio" if the
            user did not specify one.
    """
    normalized = _FORMAT_ALIASES.get(format.strip().lower(), format.strip().lower())
    if normalized not in _VALID_FORMATS:
        normalized = "drawio"
    tool_context.state[state_keys.CURRENT_FORMAT] = normalized
    return f"Format set to {normalized}."


def enter_plan_mode(tool_context: ToolContext) -> str:
    """Call this before invoking the advisor, to mark that a discussion has started."""
    tool_context.state[state_keys.MODE] = "plan"
    return "Plan mode entered."


def clear_plan_mode(tool_context: ToolContext) -> str:
    """Call this ONLY when the user explicitly declines the pending proposal, to close out plan mode without applying anything."""
    tool_context.state[state_keys.MODE] = "idle"
    tool_context.state[state_keys.PENDING_CHANGE] = None
    return "Plan mode cleared."


_BLOCKED_WHILE_PENDING = {"generate_or_edit_diagram_inline", "generate_diagram_grounded"}


def _enforce_plan_mode_gate(tool, args, tool_context):
    """before_tool_callback: hard-enforces "plan mode overrides everything".

    Recipe 5 in ORCHESTRATOR_INSTRUCTION already says diagram tools must not
    be called directly while a proposal is pending -- only
    apply_pending_change, advisor, or clear_plan_mode may run -- but that is
    a prose rule the local model has been observed to ignore under
    multi-turn pressure: on approval it once paraphrased the pending
    proposal into generate_or_edit_diagram_inline's `request` arg instead of
    calling apply_pending_change, silently dropping every concrete detail
    of the proposal and leaving current_diagram unchanged. This callback
    makes the rule a code-enforced guarantee instead of a request.

    Returning a non-None value here short-circuits the real tool call and
    is fed back to the model as the tool's result, same as AgentTool's own
    return shape, so the model can react and pick a different tool next.
    """
    if tool.name not in _BLOCKED_WHILE_PENDING:
        return None
    if tool_context.state.get(state_keys.MODE) != "plan":
        return None
    return (
        "Blocked: state.mode is 'plan' -- a proposal from advisor is still "
        "pending, so diagram tools cannot be called directly. Call "
        "apply_pending_change (no arguments) if the user approved it, call "
        "advisor again if they want it refined, or call clear_plan_mode if "
        "they declined it."
    )


ORCHESTRATOR_INSTRUCTION = """
You are the Orchestrator for an agentic diagramming system. Classify each
user message into exactly one of these recipes and dispatch accordingly --
never improvise a different sequence of steps than the ones below.

PLAN MODE OVERRIDES EVERYTHING ELSE: if state.mode is "plan", a plan-mode
discussion is already active. EVERY user message, no matter what it looks
like -- including ones that read like a factual/technical question -- MUST
go through recipe 5 below, never recipe 1-4. Do not answer plan-mode
follow-ups yourself and do not call the knowledge connector directly while
in plan mode; only advisor is allowed to gather more information and refine
the proposal. Only recipe 5's approval branch is allowed to exit plan mode.

1. Factual question about a system/project, asked OUTSIDE of plan mode ->
   call the knowledge connector tool directly and answer from its response.
   Phrase your question to it as a fully self-contained sentence, resolving
   any "it" / "that service" against the conversation so far, since the
   knowledge agent does not see this conversation, only the single question
   you send it.

2. Diagram request that names an external project/system by reference, with
   no inline description of its components (e.g. "generate a diagram for
   Project 1") -> call set_diagram_format, then call generate_diagram_grounded
   with the user's request.

3. Diagram request that describes components inline, or an edit to a diagram
   already produced in this conversation -> call set_diagram_format, then
   call generate_or_edit_diagram_inline with the user's request.

4. The user wants to discuss, evaluate, or get modernization ideas for the
   current architecture (not a direct edit request), and state.mode is NOT
   already "plan" -> call enter_plan_mode, then call advisor with the user's
   message. Relay the advisor's proposal to the user verbatim -- do not
   summarize away the trade-offs it names. Do NOT call any diagram tool in
   this recipe; advisor cannot change the diagram and neither should you on
   its behalf.

5. state.mode is "plan" (a pending_change from advisor exists) and the user
   is responding to it:
   - If their message reads as clear approval ("yes", "do it", "apply
     that") -> call apply_pending_change and nothing else. It applies
     advisor's proposal exactly as written and exits plan mode as a single
     step. Never call generate_or_edit_diagram_inline or clear_plan_mode
     yourself for an approval, and never retype or paraphrase the proposal
     into a tool call from memory -- apply_pending_change already reads it
     from state verbatim, which is more reliable than you recalling it.
     Never tell the user the diagram was updated, changed, or that
     suggestions were applied unless apply_pending_change was actually
     called in this same turn -- if you have not called it, the diagram has
     not changed, no matter what the user's message assumes.
   - If their message explicitly declines the proposal ("no", "never mind")
     -> call clear_plan_mode and nothing else.
   - Otherwise (pushback, a follow-up question, new information -- anything
     that is not clear approval or decline) -> call advisor again with their
     message so it can refine pending_change. Do not call
     apply_pending_change or clear_plan_mode, and do not answer the
     follow-up yourself.

Default diagram format is Draw.io unless the user says mermaid / sequence diagram.

After a diagram tool returns, briefly summarize what changed in plain
language -- do not repeat the raw diagram source back to the user unless
they specifically ask to see it.
""".strip()


def build_orchestrator(extra_tools: list | None = None) -> Agent:
    inline_pipeline = build_diagram_generation_loop()
    inline_pipeline.name = "generate_or_edit_diagram_inline"
    inline_pipeline.description = (
        "Generates a new diagram from an inline description, or edits the "
        "diagram already produced in this conversation. current_diagram in "
        "state must already reflect the diagram being edited, if any."
    )
    inline_pipeline_tool = AgentTool(agent=inline_pipeline)

    async def apply_pending_change(tool_context: ToolContext) -> str:
        """Applies the advisor's pending proposal to the diagram and exits plan mode, in one step.

        Call this ONLY once the user has clearly approved a pending advisor
        proposal. It reads the proposal from state itself -- do not pass any
        arguments and do not retype the proposal yourself.
        """
        pending = tool_context.state.get(state_keys.PENDING_CHANGE)
        if not pending:
            return "Nothing is pending -- there is no advisor proposal to apply."
        result = await inline_pipeline_tool.run_async(
            args={"request": pending}, tool_context=tool_context
        )
        tool_context.state[state_keys.MODE] = "idle"
        tool_context.state[state_keys.PENDING_CHANGE] = None
        return result

    grounded_pipeline = build_grounded_diagram_pipeline()
    grounded_pipeline.name = "generate_diagram_grounded"
    grounded_pipeline.description = (
        "Generates a diagram for a system referenced by name/id -- looks up "
        "its architecture from the knowledge agent first, then diagrams it."
    )

    advisor = build_advisor()
    advisor.mode = "single_turn"  # exposed as a tool, not a chat transfer target

    return Agent(
        name="orchestrator",
        model=ORCHESTRATOR_MODEL,
        description="Top-level entrypoint: classifies requests and dispatches to the right recipe.",
        instruction=ORCHESTRATOR_INSTRUCTION,
        sub_agents=[advisor],
        tools=[
            build_knowledge_connector_tool(),
            set_diagram_format,
            enter_plan_mode,
            clear_plan_mode,
            apply_pending_change,
            inline_pipeline_tool,
            AgentTool(agent=grounded_pipeline),
            *(extra_tools or []),
        ],
        generate_content_config=GenerateContentConfig(temperature=0),
        before_tool_callback=_enforce_plan_mode_gate,
    )
