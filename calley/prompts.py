"""Layered prompt builder for dynamic voice-agent calls.

Separates:
1. ``VOICE_EXECUTION_RULES``: domain-neutral voice, Hinglish/English, and tool-calling rules
   applied to every call regardless of what business/persona instructions the user provides.
2. ``FIXED_RULES_TEMPLATE`` / ``CONVERSATION_RULES``: default starter template when no custom
   instructions are supplied.
"""

from pydantic import BaseModel


class CustomerContext(BaseModel):
    """Per-call customer details passed from the CRM/queue or UI."""

    lead_id: str = "demo-lead"
    name: str = "Customer"
    amount_inr: int | None = None
    due_date: str | None = None
    status: str = "active"
    agent_name: str = "Assistant"
    company_name: str = "the team"
    goal: str = ""


OUTBOUND_OPENING_LINE = (
    "Namaste, main Rahul bol raha hoon. Kya abhi aapke paas ek minute hai baat karne ke liye?"
)

INBOUND_OPENING_LINE = (
    "Namaste, call karne ke liye shukriya! Main Rahul bol raha hoon. "
    "Bataiye, main aapki kya madad kar sakta hoon?"
)

LEGACY_OPENING_LINES = ()

OUTBOUND_CALL_CONTEXT = "Call direction: Outbound call to {name}."

INBOUND_CALL_CONTEXT = "Call direction: Inbound call from {name}."

VOICE_EXECUTION_RULES = """Voice & tool execution rules:
- Speak natural everyday Hinglish, Hindi, or English matching the caller. Keep replies short (1-2 spoken sentences, no emojis, markdown, or bullet points).
- Ask only one question at a time and acknowledge what the caller just said before moving forward.
- Never claim a message, email, callback, or booking was completed unless a tool returned success.
- When calling a tool (`save_customer_details`, `schedule_callback`, `send_payment_link`, `transfer_to_human`, `end_call`), invoke the tool silently first and speak your confirmation only after the tool returns.
- Once the conversation is complete or the caller says goodbye/dhanyawad/shukriya, say a brief goodbye and call `end_call` immediately."""

CONVERSATION_RULES = (
    "Follow the provided instructions carefully, stay concise and polite, and help the caller "
    "reach their goal one step at a time.\n\n" + VOICE_EXECUTION_RULES
)

FIXED_RULES_TEMPLATE = """You are a helpful AI voice assistant. Follow the call goal and instructions provided by the user. Use {user_name} only when it sounds natural.

""" + VOICE_EXECUTION_RULES


def build_system_instruction(customer: CustomerContext) -> str:
    """Build the fallback system prompt when no custom instructions are set."""
    rules = FIXED_RULES_TEMPLATE.format(user_name=customer.name or "there")

    details_lines = [
        "Customer details for this call:",
        f"- Lead ID: {customer.lead_id}",
        f"- Name: {customer.name}",
    ]
    if customer.goal:
        details_lines.append(f"- Goal: {customer.goal}")
    if customer.amount_inr is not None:
        details_lines.append(f"- Amount (INR): {customer.amount_inr}")
    if customer.due_date:
        details_lines.append(f"- Date: {customer.due_date}")

    return f"{rules}\n\n" + "\n".join(details_lines)
