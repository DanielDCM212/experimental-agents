"""Grounded generation recipe (§5): a diagram request that names an external
project/system rather than describing it inline. Two grounding mechanisms,
per D1:
  1. Ground -- one broad query up front ("what is the architecture of X").
  2. Generate's own live drill-down -- Generate holds the Knowledge Connector
     as its own tool, capped at MAX_GROUNDING_DRILLDOWNS via before_tool_callback
     so the bound is code-enforced, not just requested in the prompt.
"""

from google.adk.agents import Agent
from google.adk.models.lite_llm import LiteLlm
from google.genai.types import GenerateContentConfig

from diagram_agent import state_keys
from diagram_agent.diagram_pipeline import build_diagram_generation_loop
from diagram_agent.knowledge_connector import build_knowledge_connector_tool
from diagram_agent.workflow_agents import SequentialPipeline

GROUND_MODEL = LiteLlm(model="ollama_chat/llama3.1:8b")
MAX_GROUNDING_DRILLDOWNS = 3


def _limit_drilldown_calls(tool, args, tool_context):
    """before_tool_callback: hard-caps Generate's live drill-down calls.

    Returning a non-None value here short-circuits the real tool call and
    is used as the tool's result instead -- matching AgentTool's own return
    shape (a plain string), so this is indistinguishable from a real answer
    to the calling model.
    """
    if tool.name != "remote_knowledge_agent":
        return None
    # The counter is reset to 0 for every pipeline invocation by
    # _before_agent_check_cache (diagram_pipeline.py), so this budget is
    # per-generation, not per-session.
    count = tool_context.state.get(state_keys.DRILLDOWN_COUNT, 0)
    if count >= MAX_GROUNDING_DRILLDOWNS:
        return (
            "Drill-down budget exhausted for this generation. Proceed with "
            "what you already know; mark any remaining unknowns as such in "
            "the diagram rather than asking again."
        )
    tool_context.state[state_keys.DRILLDOWN_COUNT] = count + 1
    return None


def build_ground_step(name: str = "ground") -> Agent:
    knowledge_connector_tool = build_knowledge_connector_tool()
    return Agent(
        name=name,
        model=GROUND_MODEL,
        description="Runs one broad knowledge-agent query to gather background before diagram generation.",
        instruction=(
            "The user wants a diagram of a system referenced by name (e.g. a "
            "project id). Call the knowledge connector tool with one broad, "
            "self-contained question asking for that system's architecture. "
            "Then summarize the answer plainly -- this summary becomes "
            "background context for the diagram generator, so keep every "
            "concrete fact (component names, internal/external, protocols) "
            "and drop only filler words."
        ),
        tools=[knowledge_connector_tool],
        generate_content_config=GenerateContentConfig(temperature=0),
        output_key=state_keys.GROUNDING_CONTEXT,
    )


def build_grounded_diagram_pipeline(name: str = "grounded_diagram_pipeline") -> SequentialPipeline:
    generate_kc_tool = build_knowledge_connector_tool()
    loop = build_diagram_generation_loop(generate_tools=[generate_kc_tool])
    # Cap Generate's own live drill-down; Validate never gets this tool, so
    # the callback only ever needs to watch for the one tool name.
    for sub_agent in loop.sub_agents:
        if sub_agent.name == "generate":
            sub_agent.before_tool_callback = _limit_drilldown_calls

    return SequentialPipeline(
        name=name,
        sub_agents=[build_ground_step(), loop],
    )
