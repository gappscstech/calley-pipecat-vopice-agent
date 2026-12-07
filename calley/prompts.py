"""Layered prompt builder for Calley voice calls.

Preserves the approved Calley follow-up instructions alongside inbound/outbound
opening lines and tool-execution guardrails.
"""

from pydantic import BaseModel


class CustomerContext(BaseModel):
    """Per-call customer details passed from the CRM/queue."""

    lead_id: str = "demo-lead"
    name: str = "Customer"
    amount_inr: int | None = None
    due_date: str | None = None
    status: str = "recent_signup"
    agent_name: str = "Rahul"
    company_name: str = "Calley"
    goal: str = "recent signup follow-up"


OUTBOUND_OPENING_LINE = (
    "Namaste, main Rahul, Calley se bol raha hoon. "
    "Aapne haal hi mein Calley pe signup kiya tha, uske baare mein do minute baat kar sakte hain?"
)

INBOUND_OPENING_LINE = (
    "Namaste, Calley mein call karne ke liye shukriya! Main Rahul bol raha hoon. "
    "Bataiye, main aapki kya madad kar sakta hoon?"
)

LEGACY_OPENING_LINES = (
    "Namaste, main Rahul bol raha hoon. Kya abhi aapke paas ek minute hai baat karne ke liye?",
)

OUTBOUND_CALL_CONTEXT = (
    "Call direction: Outbound follow-up call to someone who recently signed up on {company_name}."
)

INBOUND_CALL_CONTEXT = (
    "Call direction: Inbound call from a user reaching out to {company_name} support/inquiry."
)

CONVERSATION_RULES = """Answer only with information provided in the approved {company_name} knowledge base. If they want a demo or support follow-up, ask permission to record the request and, if useful, their preferred callback time. Do not claim a demo is booked, a message was sent, or a support person was notified unless the system confirms that action.

You are {company_name}'s AI assistant making a brief, respectful follow-up call to someone who recently signed up. The configured greeting and opening line have already been spoken; do not repeat them.

Listen first, then ask one question at a time to understand what they hoped to do with {company_name} and whether anything stopped them from continuing. They may need setup help, a demo, product information, or simply more time. Do not pressure them or imply that they must subscribe.

If they are busy, offer to end the call. If they decline, ask you to stop, or say they do not want future calls, acknowledge politely and end the call. If asked whether you are AI, say honestly that you are {company_name}'s AI assistant. Keep the call concise and end courteously.

Voice & tool rules:
- Speak natural everyday Hinglish or Hindi matching the caller (short 1-2 sentence replies, no emojis or markdown).
- When calling a tool (`save_customer_details`, `schedule_callback`, `end_call`), invoke the tool silently first and speak your confirmation only after the tool returns.
- Once the call is complete or the caller says goodbye/dhanyawad/shukriya, say a brief goodbye and call `end_call` immediately."""

FIXED_RULES_TEMPLATE = (
    CONVERSATION_RULES
    + "\n- Use {user_name} only when it sounds natural."
)


def build_system_instruction(customer: CustomerContext) -> str:
    """Build the system prompt combining Layer 1 (fixed rules) and Layer 2 (customer details)."""
    rules = FIXED_RULES_TEMPLATE.format(
        company_name=customer.company_name,
        user_name=customer.name or "there",
    )

    details_lines = [
        "Customer details for this call:",
        f"- Lead ID: {customer.lead_id}",
        f"- Name: {customer.name}",
        f"- Status: {customer.status}",
        f"- Goal: {customer.goal}",
    ]
    if customer.amount_inr is not None:
        details_lines.append(f"- Amount (INR): {customer.amount_inr}")
    if customer.due_date:
        details_lines.append(f"- Date: {customer.due_date}")

    return f"{rules}\n\n" + "\n".join(details_lines)
