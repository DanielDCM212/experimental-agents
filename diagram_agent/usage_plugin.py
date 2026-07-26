"""Tracks token usage across the whole agent tree, not just the top-level
session -- adk web's own counter only sums events in the session it
displays, but every sub-pipeline (Generate/Validate repair loop, advisor,
transcriber, grounded generation) runs through AgentTool/MultimodalAgentTool
in a throwaway child session that's discarded after the call. Plugins are
forwarded into those child runners by default (include_plugins=True in both
the stock AgentTool and MultimodalAgentTool), so after_model_callback still
fires for every one of those nested LLM calls and gives an accurate total.
"""

import logging

from google.adk.plugins.base_plugin import BasePlugin

logger = logging.getLogger(__name__)


class TokenUsagePlugin(BasePlugin):
    def __init__(self):
        super().__init__(name="token_usage")
        self.prompt_tokens = 0
        self.output_tokens = 0

    async def after_model_callback(self, *, callback_context, llm_response):
        usage = llm_response.usage_metadata
        if not usage:
            return None
        self.prompt_tokens += usage.prompt_token_count or 0
        self.output_tokens += usage.candidates_token_count or 0
        logger.info(
            "[%s] +%s/%s prompt/output tokens (running total: %s/%s)",
            callback_context.agent_name,
            usage.prompt_token_count or 0,
            usage.candidates_token_count or 0,
            self.prompt_tokens,
            self.output_tokens,
        )
        return None
