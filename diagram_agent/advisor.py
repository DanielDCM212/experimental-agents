"""Advisor (D4): plan mode. Structurally read-only -- it has no Generate tool
and no way to write current_diagram, so it cannot mutate the diagram
regardless of what it concludes mid-discussion.

Its output is structured (AdvisorTurn): a plain-language `reply` for the user,
plus a `proposal` field that is non-null ONLY when one concrete change is
actually awaiting confirmation. The Router copies `proposal` into
state.pending_change in code -- so a clarifying question or an aside can no
longer become the pending change by accident (the old output_key capture bug).
"""

from google.adk.agents import Agent
from google.adk.agents.readonly_context import ReadonlyContext
from google.adk.models.lite_llm import LiteLlm
from google.genai.types import GenerateContentConfig

from diagram_agent import state_keys
from diagram_agent.knowledge_connector import build_knowledge_connector_tool
from diagram_agent.schemas import AdvisorTurn

ADVISOR_MODEL = LiteLlm(model="ollama_chat/gemma3:12b")  # open question (doc §9): may warrant a stronger-reasoning model than Generate

# Unlike every other agent in this system, the advisor's job is genuinely
# generative -- proposing architecture trade-offs, not extracting/classifying
# a ground truth. temperature=0 (matching everywhere else) was observed to
# make it default to the single highest-probability "textbook" swap every
# time (RabbitMQ -> SQS, Postgres -> Aurora, ...) regardless of context.
# AdvisorTurn's output_schema already constrains structure independent of
# temperature, so this only affects idea diversity, not format compliance.
ADVISOR_TEMPERATURE = 0.4


def _build_instruction(ctx: ReadonlyContext) -> str:
    current = ctx.state.get(state_keys.CURRENT_DIAGRAM)
    fmt = ctx.state.get(state_keys.CURRENT_FORMAT, "drawio")
    diagram_block = (
        f"Current diagram ({fmt}):\n{current}"
        if current
        else "No diagram has been generated yet in this conversation."
    )

    pending = ctx.state.get(state_keys.PENDING_CHANGE)
    pending_block = (
        "The proposal currently awaiting the user's confirmation:\n"
        f"{pending}"
        if pending
        else "Nothing has been proposed yet in this discussion."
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
        "burden vs. vendor lock-in), not just the swap. End your reply by "
        "asking the user to confirm if they want it applied.\n\n"
        "Your final answer must be a single JSON object with exactly these "
        "fields:\n"
        '- "reply": what you say to the user, in plain language.\n'
        '- "proposal": the COMPLETE, CUMULATIVE set of changes currently '
        "proposed in this discussion, written as one self-contained "
        "instruction a diagram editor could apply without seeing this "
        "conversation (name the exact components and products). Whenever "
        "your reply proposes, extends, or modifies ANY change -- even while "
        "also answering a question -- you must restate the FULL updated set "
        "here, including every change proposed earlier that still stands, "
        "not just the newest one. Set it to null ONLY when your reply "
        "changes nothing about what is proposed (e.g. it purely answers a "
        "question or asks one).\n\n"
        "Examples of the contract:\n\n"
        "User: Could we modernize the queue?\n"
        '{"reply": "I suggest replacing the self-managed RabbitMQ with '
        "Amazon SQS. Trade-off: far less ops burden, but more vendor "
        'lock-in. Confirm if you want this applied.", "proposal": "Replace '
        'the RabbitMQ notifications queue with Amazon SQS."}\n\n'
        "User (a proposal to replace RabbitMQ with SQS is pending): we also "
        "want the database in the cloud\n"
        '{"reply": "Then let\'s also move Postgres to Amazon Aurora '
        "PostgreSQL -- managed HA and backups, at the cost of per-instance "
        'pricing. Confirm to apply both changes.", "proposal": "Replace the '
        "RabbitMQ notifications queue with Amazon SQS; migrate the Postgres "
        'orders database to Amazon Aurora PostgreSQL."}\n\n'
        "User (same pending proposal): why SQS instead of Kafka?\n"
        '{"reply": "SQS is fully managed with per-request pricing and no '
        "cluster to operate; Kafka gives you replay and ordering guarantees "
        'but you run the cluster. For this workload SQS is enough.", '
        '"proposal": null}\n\n'
        f"{pending_block}\n\n"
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
        generate_content_config=GenerateContentConfig(temperature=ADVISOR_TEMPERATURE),
        output_schema=AdvisorTurn,
        output_key=state_keys.ADVISOR_OUTCOME,
    )
