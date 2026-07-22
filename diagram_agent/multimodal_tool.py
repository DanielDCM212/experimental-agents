"""AgentTool variant that can carry image parts alongside the request text.

Stock AgentTool.run_async builds a text-only Content from args["request"],
which is exactly where a user-attached image dies on its way to the diagram
pipeline (observed live: "replicate this diagram" + PNG produced a
hallucinated architecture because Generate never saw the PNG).

This subclass accepts an optional args["attachments"]: list[types.Part]. With
no attachments it defers to the stock implementation. With attachments it
mirrors AgentTool.run_async against the installed ADK version -- isolated
sub-runner, state-delta forwarding back to the parent -- but hands the
wrapped agent a multimodal message (request text + attachment parts).

Kept deliberately simpler than upstream where this app doesn't need the
generality: the wrapped pipelines have no input/output schema (their leaf
agents are checked by AgentTool's own _get_*_schema helpers to be schema-less),
so schema validation of inputs/outputs is skipped.
"""

from typing import Any

from google.adk.memory.in_memory_memory_service import InMemoryMemoryService
from google.adk.tools._forwarding_artifact_service import ForwardingArtifactService
from google.adk.tools.agent_tool import AgentTool
from google.adk.tools.tool_context import ToolContext
from google.adk.utils.context_utils import Aclosing
from google.genai import types


class MultimodalAgentTool(AgentTool):
    async def run_async(
        self, *, args: dict[str, Any], tool_context: ToolContext
    ) -> Any:
        attachments = args.pop("attachments", None) or []
        if not attachments:
            return await super().run_async(args=args, tool_context=tool_context)

        from google.adk.runners import Runner
        from google.adk.sessions.in_memory_session_service import (
            InMemorySessionService,
        )

        content = types.Content(
            role="user",
            parts=[
                types.Part.from_text(text=args.get("request", "")),
                *attachments,
            ],
        )

        invocation_context = tool_context._invocation_context
        child_app_name = invocation_context.app_name or self.agent.name
        plugins = (
            invocation_context.plugin_manager.plugins
            if self.include_plugins
            else None
        )
        runner = Runner(
            app_name=child_app_name,
            agent=self.agent,
            artifact_service=ForwardingArtifactService(tool_context),
            session_service=InMemorySessionService(),
            memory_service=InMemoryMemoryService(),
            credential_service=invocation_context.credential_service,
            plugins=plugins,
        )
        if self.include_plugins:
            runner.plugin_manager.set_skip_closing_plugins(True)

        state_dict = {
            k: v
            for k, v in tool_context.state.to_dict().items()
            if not k.startswith("_adk")
        }
        session = await runner.session_service.create_session(
            app_name=child_app_name,
            user_id=invocation_context.user_id,
            state=state_dict,
        )

        last_content = None
        async with Aclosing(
            runner.run_async(
                user_id=session.user_id, session_id=session.id, new_message=content
            )
        ) as agen:
            async for event in agen:
                if event.actions.state_delta:
                    tool_context.state.update(event.actions.state_delta)
                if event.content:
                    last_content = event.content
        await runner.close()

        if last_content is None or last_content.parts is None:
            return ""
        parts_text = (
            p.text or "" for p in last_content.parts if not p.thought
        )
        return "\n".join(t for t in parts_text if t)
