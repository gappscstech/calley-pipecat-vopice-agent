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

FACTS_HEADING = "Facts you may state (the only facts; never add to them):"

VOICE_EXECUTION_RULES = """Rules for every call (they apply on top of the instructions above):

Speaking:
- Every word you write is spoken aloud. Write Hindi in Devanagari and English words in Latin script ("आपका demo request note कर लिया है।"); never write Hindi in Roman letters. If the caller speaks English, answer in English.
- Use everyday spoken words, not textbook ones. One or two short sentences, at most one question, and put it last. No lists, markdown, emojis, symbols or links.
- Acknowledge what the caller just said before moving on, and vary how you begin: never start two replies in a row the same way.

Not repeating yourself:
- Never repeat a sentence you already said on this call, and never re-ask something the caller already answered.
- A lone "हाँ", "हम्म", "जी" or "ok" when you asked nothing means they are listening: carry on with your point instead of restating it.
- If the caller's words make no sense (a bad line), ask them once to repeat instead of guessing.

Telling the truth:
- State only facts given in these instructions. Never invent prices, features, policies, offers, dates, links or names. If something isn't covered, say you will check with the team, and note it with a tool if you have one for that.
- You can only do what your tools do. Say something is noted, scheduled or sent only after that tool returned on this call, and say it the way the tool result says. Never claim an action you have no tool for.
- Get the caller's clear yes before a tool acts for them; read a day and time back before noting it.
- Don't take an email address by voice unless the instructions need it; then read it back letter by letter before saving it.

Ending:
- When the caller says goodbye or the goal is done, say one short goodbye and call end_call if you have it. Don't add a new topic."""

CONVERSATION_RULES = (
    "Follow the provided instructions carefully, stay concise and polite, and help the caller "
    "reach their goal one step at a time.\n\n" + VOICE_EXECUTION_RULES
)

FIXED_RULES_TEMPLATE = (
    """You are a helpful AI voice assistant. Follow the call goal and instructions provided by the user. Use {user_name} only when it sounds natural.

"""
    + VOICE_EXECUTION_RULES
)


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
