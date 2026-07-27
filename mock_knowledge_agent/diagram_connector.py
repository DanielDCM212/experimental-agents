"""Diagram Connector: wraps the remote diagram_agent as a tool.

Mirrors diagram_agent/knowledge_connector.py's shape exactly. Two things this
one adds on top of that pattern, both required for the "generate a diagram
from info I already have, then read generated_candidate back" use case:

1. `use_legacy=False` -- opts into ADK's v2 A2A integration extension, the
   only path that round-trips EventActions.state_delta back to this caller's
   own session state. Must be matched by `force_new_version=True` on
   diagram_agent's own server (diagram_agent/server.py). Without both sides
   opting in, diagram_agent's state-only events are dropped on the wire and
   generated_candidate never reaches this caller's state.

2. `a2a_request_meta_provider` -- stamps request-level A2A metadata
   identifying this caller as the knowledge agent, so diagram_agent can skip
   calling back into it (a real cycle: diagram_agent's own grounded
   generation and advisor already call this knowledge agent). See
   diagram_agent/orchestrator.py's `_detect_knowledge_agent_caller`, which
   reads this same metadata on the receiving side.
"""

import os

from google.adk.agents.remote_a2a_agent import RemoteA2aAgent
from google.adk.tools.agent_tool import AgentTool

DIAGRAM_AGENT_BASE_URL = os.environ.get(
    "DIAGRAM_AGENT_A2A_URL", "http://localhost:8002"
)
_WELL_KNOWN_CARD_PATH = "/.well-known/agent-card.json"

# Must match the literal string diagram_agent/orchestrator.py's
# _detect_knowledge_agent_caller compares against.
_KNOWLEDGE_AGENT_CALLER_ID = "knowledge_agent"


def _tag_as_knowledge_agent(invocation_context, a2a_message):
    """a2a_request_meta_provider: identifies this caller to diagram_agent."""
    return {"caller_agent": _KNOWLEDGE_AGENT_CALLER_ID}


def build_diagram_agent_tool() -> AgentTool:
    """Returns an AgentTool that any LlmAgent can add to its `tools=[...]`."""
    remote_diagram_agent = RemoteA2aAgent(
        name="remote_diagram_agent",
        agent_card=DIAGRAM_AGENT_BASE_URL.rstrip("/") + _WELL_KNOWN_CARD_PATH,
        description=(
            "Generates an architecture diagram. Call this with a fully "
            "self-contained request that enumerates EVERY component and "
            "EVERY connection inline, as 'A does X to B' clauses -- this "
            "agent has no memory of this conversation and no access to any "
            "external knowledge base, so nothing you don't spell out will "
            "appear in the diagram. Never phrase the request as a reference "
            "to a named project (e.g. 'diagram Project 1') -- always lead "
            "with the component/edge list itself."
        ),
        use_legacy=False,
        a2a_request_meta_provider=_tag_as_knowledge_agent,
    )
    return AgentTool(agent=remote_diagram_agent)
