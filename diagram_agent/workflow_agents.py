"""Sequential and bounded-loop composition for sub-agents.

google-adk's own SequentialAgent/LoopAgent are deprecated in favor of a new
Workflow graph engine, but Workflow cannot yet be used as an LlmAgent
sub-agent or wrapped by AgentTool -- which is exactly how this app exposes
its pipelines to the orchestrator -- so there is no drop-in replacement yet.
These reimplement the same two composition patterns directly on BaseAgent
(itself not deprecated), matching the upstream classes' run/escalate/pause
semantics minus resumable-invocation bookkeeping, which this app never
enables.
"""

from collections.abc import AsyncGenerator
from contextlib import aclosing

from google.adk.agents import BaseAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event


class SequentialPipeline(BaseAgent):
    """Runs sub_agents in order, stopping early if one requests a pause."""

    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
        for sub_agent in self.sub_agents:
            async with aclosing(sub_agent.run_async(ctx)) as agen:
                async for event in agen:
                    yield event
                    if ctx.should_pause_invocation(event):
                        return


class RepairLoop(BaseAgent):
    """Runs sub_agents in a loop until one escalates or max_iterations is hit."""

    max_iterations: int | None = None

    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
        times_looped = 0
        while not self.max_iterations or times_looped < self.max_iterations:
            should_exit = False
            for sub_agent in self.sub_agents:
                async with aclosing(sub_agent.run_async(ctx)) as agen:
                    async for event in agen:
                        yield event
                        if event.actions.escalate:
                            should_exit = True
                        if ctx.should_pause_invocation(event):
                            return
                if should_exit:
                    break
            if should_exit:
                break
            times_looped += 1
