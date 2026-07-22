"""Knowledge Connector (D1): wraps the remote A2A knowledge agent as a tool.

Design note: pronoun/follow-up resolution ("what is that service?") does not
need a bespoke rewrite step. Any LlmAgent that holds this tool already has the
conversation history in its own context window, so when it decides how to
phrase the outgoing question it naturally resolves "that service" against
what was said earlier in the same conversation -- the model composes a
self-contained question as a side effect of normal tool-call reasoning.
The instruction below exists to make that expectation explicit rather than
implicit, since the remote agent itself does not see this conversation.
"""

import os

from google.adk.agents.remote_a2a_agent import RemoteA2aAgent
from google.adk.tools.agent_tool import AgentTool

KNOWLEDGE_AGENT_BASE_URL = os.environ.get(
    "KNOWLEDGE_AGENT_A2A_URL", "http://localhost:8001"
)
_WELL_KNOWN_CARD_PATH = "/.well-known/agent-card.json"


def build_knowledge_connector_tool() -> AgentTool:
    """Returns an AgentTool that any LlmAgent can add to its `tools=[...]`."""
    remote_knowledge_agent = RemoteA2aAgent(
        name="remote_knowledge_agent",
        agent_card=KNOWLEDGE_AGENT_BASE_URL.rstrip("/") + _WELL_KNOWN_CARD_PATH,
        description=(
            "Company architecture knowledge base. Call this with a fully "
            "self-contained question -- spell out what 'it' or 'that service' "
            "refers to using the conversation so far, since this agent does not "
            "see your conversation history, only the single question you send."
        ),
    )
    return AgentTool(agent=remote_knowledge_agent)
