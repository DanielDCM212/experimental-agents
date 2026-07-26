from google.adk.apps.app import App

from diagram_agent.orchestrator import build_orchestrator
from diagram_agent.usage_plugin import TokenUsagePlugin

app = App(
    name="diagram_agent",
    root_agent=build_orchestrator(),
    plugins=[TokenUsagePlugin()],
)
