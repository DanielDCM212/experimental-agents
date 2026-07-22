"""Advisor (D4): plan mode. Structurally read-only -- it has no Generate tool
and no way to write current_diagram, so it cannot mutate the diagram
regardless of what it concludes mid-discussion. Its only output is a plain-
language proposal, saved to state.pending_change via output_key.
"""

from google.adk.agents import Agent
from google.adk.agents.readonly_context import ReadonlyContext
from google.adk.models.lite_llm import LiteLlm
from google.genai.types import GenerateContentConfig

from diagram_agent import state_keys
from diagram_agent.knowledge_connector import build_knowledge_connector_tool

ADVISOR_MODEL = LiteLlm(model="ollama_chat/llama3.1:8b")  # open question (doc §9): may warrant a stronger-reasoning model than Generate


def _build_instruction(ctx: ReadonlyContext) -> str:
    current = ctx.state.get(state_keys.CURRENT_DIAGRAM)
    fmt = ctx.state.get(state_keys.CURRENT_FORMAT, "drawio")
    diagram_block = (
        f"Current diagram ({fmt}):\n{current}"
        if current
        else "No diagram has been generated yet in this conversation."
    )
    return (
        "You discuss and evaluate the current architecture with the user -- "
        "e.g. proposing modern cloud equivalents (AWS/GCP/Azure) or "
        "efficiency improvements. You can read the current diagram and ask "
        "the knowledge connector read-only questions, but you have NO way to "
        "change the diagram yourself. You only ever propose a change in "
        "plain language for the user to review and explicitly confirm. "
        "Never claim you've applied anything -- you can't.\n\n"
        "When proposing a change, name the concrete trade-off (e.g. ops "
        "burden vs. vendor lock-in), not just the swap. End your proposal "
        "by asking the user to confirm if they want it applied.\n\n"
        f"{diagram_block}"
    )


def build_advisor() -> Agent:
    return Agent(
        name="advisor",
        model=ADVISOR_MODEL,
        description=(
            "Plan mode: discusses and evaluates the architecture, proposes "
            "changes in plain language. Cannot modify the diagram itself."
        ),
        instruction=_build_instruction,
        tools=[build_knowledge_connector_tool()],
        generate_content_config=GenerateContentConfig(temperature=0),
        output_key=state_keys.PENDING_CHANGE,
    )
