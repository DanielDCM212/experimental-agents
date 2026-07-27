"""Run diagram_agent as a standalone A2A server, for remote callers.

    .venv\\Scripts\\python.exe -m diagram_agent.server

Two things this app's default `adk web` setup doesn't give a remote caller,
both required for the "agent calls diagram_agent, reads generated_candidate
back from its own state_delta" use case (see mock_knowledge_agent's
diagram_connector.py for the calling side):

1. `to_a2a` only accepts a bare agent, not an App (google-adk 2.5.0's
   AgentCardBuilder raises TypeError on anything but BaseAgent/Workflow) --
   so TokenUsagePlugin (agent.py) would be silently dropped unless a real
   Runner built from the App is passed through `runner=`.
2. ADK's DEFAULT A2A path drops any state-only event entirely (RecipeRouter
   yields several, e.g. orchestrator.py's format/mode-setting events) and,
   even for content-bearing events, the legacy client never reads
   `state_delta` back out of the response -- only the v2 "new integration
   extension" round-trips it. `force_new_version=True` here negotiates that
   unconditionally; the calling RemoteA2aAgent must set `use_legacy=False`
   to match.
"""

import os

import uvicorn
from google.adk.a2a.executor.a2a_agent_executor import A2aAgentExecutor
from google.adk.a2a.utils.agent_to_a2a import to_a2a
from google.adk.artifacts.in_memory_artifact_service import InMemoryArtifactService
from google.adk.auth.credential_service.in_memory_credential_service import (
    InMemoryCredentialService,
)
from google.adk.memory.in_memory_memory_service import InMemoryMemoryService
from google.adk.runners import Runner
from google.adk.sessions.in_memory_session_service import InMemorySessionService

from diagram_agent.agent import app as adk_app

HOST = os.environ.get("DIAGRAM_AGENT_HOST", "localhost")
PORT = int(os.environ.get("DIAGRAM_AGENT_PORT", "8002"))

_runner = Runner(
    app=adk_app,  # carries plugins=[TokenUsagePlugin()] -- see point 1 above
    artifact_service=InMemoryArtifactService(),
    session_service=InMemorySessionService(),
    memory_service=InMemoryMemoryService(),
    credential_service=InMemoryCredentialService(),
)

app = to_a2a(
    adk_app.root_agent,
    host=HOST,
    port=PORT,
    runner=_runner,
    agent_executor_factory=lambda r: A2aAgentExecutor(runner=r, force_new_version=True),
)

if __name__ == "__main__":
    uvicorn.run(app, host=HOST, port=PORT)
