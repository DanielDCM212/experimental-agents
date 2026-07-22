from google.adk.agents import Agent
from google.adk.models.lite_llm import LiteLlm

KNOWLEDGE_MODEL = LiteLlm(model="ollama_chat/llama3.1:8b")

PROJECT_1_FACTS = """
Project 1 architecture facts:
- checkout-web: a public-facing web application. External. Users interact with it
  directly in their browser.
- payments-api: an internal REST API, not exposed to the public internet. Talks to
  the external Stripe API to process charges.
- notifications-queue: a self-managed RabbitMQ message queue, internal. Decouples
  order placement from sending confirmation emails.
- order-service: an internal REST API. Owns the Postgres "orders" database.
  Publishes events to notifications-queue after an order is placed.
- orders-db: an internal PostgreSQL database, owned exclusively by order-service.

Flow: checkout-web calls payments-api to charge the customer, then calls
order-service to create the order. order-service writes to orders-db and
publishes an event to notifications-queue, which triggers a confirmation email.
""".strip()

root_agent = Agent(
    name="mock_knowledge_agent",
    model=KNOWLEDGE_MODEL,
    description=(
        "Toy company-architecture knowledge agent standing in for a real one, "
        "for local development of the Agentic Diagramming System only."
    ),
    instruction=(
        "You are a company architecture knowledge agent used only for local "
        "development. Answer questions using ONLY the facts below. If asked "
        "about anything outside these facts, say plainly that you don't have "
        "information on it rather than guessing.\n\n"
        f"{PROJECT_1_FACTS}\n\n"
        "Answer concisely and factually, in a few sentences. If a follow-up "
        "question is ambiguous (e.g. 'what is that service?'), use the "
        "conversation so far to figure out what it refers to."
    ),
)
