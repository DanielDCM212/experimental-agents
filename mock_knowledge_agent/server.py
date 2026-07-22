"""Run the mock knowledge agent as a standalone A2A server, for local dev.

    .venv\\Scripts\\python.exe -m mock_knowledge_agent.server
"""

import uvicorn
from google.adk.a2a.utils.agent_to_a2a import to_a2a

from mock_knowledge_agent.agent import root_agent

HOST = "localhost"
PORT = 8001

app = to_a2a(root_agent, host=HOST, port=PORT)

if __name__ == "__main__":
    uvicorn.run(app, host=HOST, port=PORT)
