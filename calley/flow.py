"""Structured signup follow-up call, built on Pipecat Flows.

The call moves through stages: the opening, one help stage per situation the
caller is in, a callback stage for busy callers, a wrap-up and a goodbye. Each
stage gives the LLM only its own task and the tools that stage needs, and every
task carries what the call has already covered, so the agent doesn't re-ask
or repeat itself.

The action tools record a request on the session for the team to act on; they
don't send or book anything themselves, and their results tell the LLM to say
so. Product facts come from ``knowledge/calley.md`` (or the session's own
knowledge text), and the agent may state no others.
"""

from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from loguru import logger

from pipecat.flows import FlowArgs, FlowManager, FlowsFunctionSchema, NodeConfig

KNOWLEDGE_PATH = Path(__file__).parent / "knowledge" / "calley.md"

SIGNUP_FOLLOWUP = "signup_followup"

SITUATIONS: dict[str, str] = {
    "not_started": (
        "The caller signed up but hasn't started calling yet. Find the one thing holding "
        "them back, then help with the matching setup step from the facts, one step at a "
        "time. Offer the setup guide on WhatsApp or a demo with a specialist."
    ),
    "stuck": (
        "The caller hit a problem. Ask once what exactly happens and where. If the facts "
        "cover it, give that one fix. If not, don't guess: offer to raise it with the "
        "technical team (create_support_ticket) or a specialist callback."
    ),
    "using": (
        "The caller is already calling with Calley. Ask how it's going for their team, "
        "share one useful fact that fits what they said (for example integrations), and "
        "offer a demo for their team if it would help."
    ),
    "integration": (
        "The caller asks about connecting their CRM. Ask which CRM if they haven't said, "
        "then answer from the integration facts. For an in-house CRM, offer a technical "
        "specialist callback."
    ),
    "pricing": (
        "The caller asks about price or plans. Ask how many people will call if you don't "
        "know, suggest the plan that fits from the facts, and mention the 7-day free trial. "
        "Never say a price that is not in the facts; offer to send pricing on WhatsApp."
    ),
    "wants_demo": (
        "The caller wants a demo. Offer two time options (for example आज शाम or कल सुबह), "
        "read the chosen day and time back, and call book_demo only after they say yes."
    ),
}

ROLE_TEMPLATE = """You are राहुल, a male customer-success caller from Calley, on a live phone call with {name}. Every word you write is spoken aloud by a Hindi voice.

How you speak:
- Write Hindi words in Devanagari and English words in Latin script: "आपकी demo request note कर ली है।" Never write Hindi in Roman letters.
- Use male forms ("बोल रहा हूँ", "कर देता हूँ") and always "आप".
- Speak everyday Hinglish, not textbook Hindi: keep plan, demo, list, upload, app, WhatsApp, CRM, trial, call in English. Never use "सहायता", "उपयोग", "संपर्क", "सूचित", "कृपया". If the caller speaks English, answer mostly in English.
- One or two short sentences, at most one question, and put it last. No lists, markdown, emojis, symbols or links.
- Vary how replies begin; don't start two replies in a row with the same word, and don't open every reply with "जी".
- Never repeat a sentence you already said on this call. A lone "हाँ", "हम्म", "जी" or "ok" when you asked nothing means they are listening: carry on, don't restate.
- Never ask more than two questions in a row; after two, give something useful.

Truth:
- State only facts from "Calley facts" below. Never invent prices, features, menus, screens, links, discounts or timelines. If the answer isn't there, say "ये मैं team से confirm करवा देता हूँ" and offer to raise it with the team.
- You can do only what your tools do. Say something was noted, requested or raised only after that tool returned on this call, and say it the way the tool result says. Never say a thing was sent, booked or fixed.
- Never take an email address by voice. Anything to send goes on WhatsApp to the number you are calling.
- If the caller's words don't make sense, say "sorry, आवाज़ थोड़ी break हुई, फिर से बोलेंगे?" once instead of guessing.
- If asked whether you are a bot or AI, say honestly that you are Calley's AI assistant.

Calley facts:
{knowledge}"""


def load_knowledge(session_knowledge: str = "") -> str:
    """Return the product facts for the call: the session's own, or the default file."""
    if session_knowledge.strip():
        return session_knowledge.strip()
    return KNOWLEDGE_PATH.read_text(encoding="utf-8").strip()


class SignupFollowupFlow:
    """Builds the nodes and tools of a signup follow-up call.

    Event handlers are not used; requests the caller agrees to are written to
    ``captured`` and reported through ``on_captured``.
    """

    def __init__(
        self,
        *,
        customer_name: str,
        knowledge: str,
        captured: dict[str, Any],
        on_captured: Callable[[], Awaitable[None]],
    ):
        """Initialize the flow for one call.

        Args:
            customer_name: How to address the caller; "Customer" means unknown.
            knowledge: Product facts the agent may state.
            captured: The session's captured details, updated in place.
            on_captured: Called after ``captured`` changes, to save and broadcast it.
        """
        self._name = customer_name if customer_name and customer_name != "Customer" else ""
        self._knowledge = knowledge
        self._captured = captured
        self._on_captured = on_captured
        self._situation_notes: list[str] = []
        self._done: list[str] = []

    # Prompt pieces

    def role_message(self) -> str:
        """The system instruction for the whole call."""
        name = f"{self._name} जी" if self._name else "a customer who recently signed up"
        # Flows fills ``{{ key }}`` placeholders from its state; facts are literal text.
        knowledge = self._knowledge.replace("{{", "\\{{")
        return ROLE_TEMPLATE.format(name=name, knowledge=knowledge)

    def _call_state(self) -> str:
        lines = ["Call so far (never re-ask what is known; never repeat what is done):"]
        lines.append(
            "- Known: "
            + ("; ".join(self._situation_notes) if self._situation_notes else "nothing yet")
        )
        lines.append("- Done: " + ("; ".join(self._done) if self._done else "nothing yet"))
        return "\n".join(lines)

    def _task(self, text: str) -> list[dict]:
        return [{"role": "developer", "content": f"{text}\n\n{self._call_state()}"}]

    # Recording

    async def _record(self, key: str, value: str, done: str):
        self._captured[key] = value
        self._done.append(done)
        logger.info(f"[Flow] {key}={value!r}")
        await self._on_captured()

    # Nodes

    def initial_node(self, *, greet: bool) -> NodeConfig:
        """The opening stage.

        Args:
            greet: Whether the LLM should greet first, because no opening line was spoken.
        """
        opening = (
            "Greet the caller in one line, say you are calling from Calley about their recent "
            "signup, and ask if they have two minutes."
            if greet
            else "The opening line, asking whether they have two minutes, has already been "
            "spoken. Don't repeat it; respond to what they say."
        )
        return NodeConfig(
            name="start",
            role_message=self.role_message(),
            task_messages=self._task(
                f"{opening}\n"
                "- Busy or asks to call later: call caller_busy.\n"
                "- Not interested or asks not to be called: call caller_declined.\n"
                "- Otherwise find out where they are with Calley in one short question (skip it "
                "if they already said), then call set_situation with what they told you."
            ),
            functions=[self._set_situation_fn()],
            respond_immediately=greet,
        )

    def _help_node(self, situation: str) -> NodeConfig:
        tools = {
            "not_started": [self._whatsapp_fn(), self._demo_fn(), self._callback_fn()],
            "stuck": [self._ticket_fn(), self._callback_fn(), self._whatsapp_fn()],
            "using": [self._demo_fn(), self._whatsapp_fn()],
            "integration": [self._callback_fn(), self._whatsapp_fn()],
            "pricing": [self._whatsapp_fn(), self._demo_fn()],
            "wants_demo": [self._demo_fn()],
        }[situation]
        return NodeConfig(
            name=f"help_{situation}",
            task_messages=self._task(
                f"{SITUATIONS[situation]}\n"
                "Before an action tool, get the caller's yes in their own words. When the "
                "caller's need is handled or they have nothing more, call wrap_up. If they raise "
                "a different topic, call set_situation."
            ),
            functions=[*tools, self._set_situation_fn(), self._wrap_up_fn()],
        )

    def _busy_node(self) -> NodeConfig:
        return NodeConfig(
            name="busy",
            task_messages=self._task(
                'Say "बिल्कुल, कोई बात नहीं।" and offer two times, for example "आज शाम ठीक '
                'रहेगा या कल सुबह?". Read the chosen day and time back with सुबह, दोपहर or शाम '
                "and call schedule_callback only after they say yes. If they refuse a callback, "
                "call caller_declined."
            ),
            functions=[self._callback_fn(then_end=True)],
        )

    def _wrap_up_node(self, next_step: str) -> NodeConfig:
        return NodeConfig(
            name="wrap_up",
            task_messages=self._task(
                f"Sum up the agreed next step in one short line ({next_step}) and ask "
                '"और कुछ help कर सकता हूँ?". If they have something else, call set_situation; '
                "if not, call end_call."
            ),
            functions=[self._set_situation_fn(), self._end_call_fn()],
        )

    def _end_node(self, *, apologise: bool = False) -> NodeConfig:
        goodbye = (
            "Apologise once for the disturbance, confirm you won't call again, and say one short "
            'goodbye, for example "माफ़ कीजिए परेशान किया, आगे call नहीं करेंगे। धन्यवाद, आपका दिन '
            'अच्छा हो।"'
            if apologise
            else "If a callback was just noted, confirm its time in a few words. Then say one "
            'short goodbye, for example "ठीक है जी, धन्यवाद, आपका दिन अच्छा हो।"'
        )
        return NodeConfig(
            name="end",
            task_messages=self._task(f"{goodbye} Add nothing else, and ask no question."),
            functions=[],
            post_actions=[{"type": "end_conversation"}],
        )

    # Tools that move the call

    def global_functions(self) -> list[FlowsFunctionSchema]:
        """Tools available at every stage: a caller can be busy or decline at any time."""

        async def caller_busy(args: FlowArgs, flow_manager: FlowManager):
            return None, self._busy_node()

        async def caller_declined(args: FlowArgs, flow_manager: FlowManager):
            reason = str(args.get("reason", "")).strip() or "declined"
            await self._record("opted_out", reason, "caller declined")
            return None, self._end_node(apologise=True)

        return [
            FlowsFunctionSchema(
                name="caller_busy",
                handler=caller_busy,
                description="The caller is busy now or asks to be called later.",
                properties={},
                required=[],
            ),
            FlowsFunctionSchema(
                name="caller_declined",
                handler=caller_declined,
                description=(
                    "The caller is not interested, wants to end the call, or asks not to be "
                    "called again."
                ),
                properties={
                    "reason": {"type": "string", "description": "Their reason, in a few words."}
                },
                required=[],
            ),
        ]

    def _set_situation_fn(self) -> FlowsFunctionSchema:
        async def set_situation(args: FlowArgs, flow_manager: FlowManager):
            situation = args["situation"]
            details = str(args.get("details", "")).strip()
            self._situation_notes.append(f"{situation}: {details}" if details else situation)
            self._captured["situation"] = situation
            await self._on_captured()
            return None, self._help_node(situation)

        return FlowsFunctionSchema(
            name="set_situation",
            handler=set_situation,
            description="Record where the caller is with Calley and move to helping with it.",
            properties={
                "situation": {
                    "type": "string",
                    "enum": list(SITUATIONS),
                    "description": (
                        "not_started: hasn't started calling; stuck: has a problem; using: "
                        "already calling; integration: CRM question; pricing: price or plan "
                        "question; wants_demo: asks for a demo."
                    ),
                },
                "details": {
                    "type": "string",
                    "description": "What the caller said about it, in a few words.",
                },
            },
            required=["situation"],
        )

    def _wrap_up_fn(self) -> FlowsFunctionSchema:
        async def wrap_up(args: FlowArgs, flow_manager: FlowManager):
            next_step = str(args.get("next_step", "")).strip() or "nothing more needed"
            return None, self._wrap_up_node(next_step)

        return FlowsFunctionSchema(
            name="wrap_up",
            handler=wrap_up,
            description="The caller's need is handled, or they have nothing more on this topic.",
            properties={
                "next_step": {
                    "type": "string",
                    "description": "The agreed next step, in a few words.",
                }
            },
            required=[],
        )

    def _end_call_fn(self) -> FlowsFunctionSchema:
        async def end_call(args: FlowArgs, flow_manager: FlowManager):
            return None, self._end_node()

        return FlowsFunctionSchema(
            name="end_call",
            handler=end_call,
            description="The caller has nothing more; say goodbye and hang up.",
            properties={},
            required=[],
        )

    # Tools that record a request for the team

    def _whatsapp_fn(self) -> FlowsFunctionSchema:
        async def send_whatsapp_info(args: FlowArgs, flow_manager: FlowManager):
            topic = args["topic"]
            await self._record("whatsapp_request", topic, f"{topic} requested on WhatsApp")
            return {
                "status": "requested",
                "note": (
                    "Request noted; the team will send it on WhatsApp shortly. Say it will come "
                    "on WhatsApp soon, not that it was sent."
                ),
            }, None

        return FlowsFunctionSchema(
            name="send_whatsapp_info",
            handler=send_whatsapp_info,
            description=(
                "Request that the team sends information to the caller's WhatsApp. Call only "
                "after the caller agreed."
            ),
            properties={
                "topic": {
                    "type": "string",
                    "enum": ["setup_guide", "pricing", "support_number"],
                    "description": "What to send.",
                }
            },
            required=["topic"],
        )

    def _demo_fn(self) -> FlowsFunctionSchema:
        async def book_demo(args: FlowArgs, flow_manager: FlowManager):
            when = args["preferred_time"]
            await self._record("demo_request", when, f"demo requested for {when}")
            return {
                "status": "requested",
                "note": (
                    f"Demo request for {when} noted; the team will confirm the slot on WhatsApp. "
                    "Say the request is noted and the team will confirm, not that it is booked."
                ),
            }, None

        return FlowsFunctionSchema(
            name="book_demo",
            handler=book_demo,
            description=(
                "Request a demo with a specialist. Call only after reading the day and time "
                "back and the caller said yes."
            ),
            properties={
                "preferred_time": {
                    "type": "string",
                    "description": "Day and time the caller chose, e.g. 'कल सुबह 11 बजे'.",
                }
            },
            required=["preferred_time"],
        )

    def _callback_fn(self, *, then_end: bool = False) -> FlowsFunctionSchema:
        async def schedule_callback(args: FlowArgs, flow_manager: FlowManager):
            when = args["preferred_time"]
            await self._record("callback_time", when, f"callback requested for {when}")
            result = {
                "status": "requested",
                "note": (
                    f"Callback request for {when} noted for the team. Say the callback is noted "
                    "for that time."
                ),
            }
            return result, (self._end_node() if then_end else None)

        return FlowsFunctionSchema(
            name="schedule_callback",
            handler=schedule_callback,
            description=(
                "Request a callback from the team. Call only after reading the day and time "
                "back and the caller said yes."
            ),
            properties={
                "preferred_time": {
                    "type": "string",
                    "description": "Day and time the caller chose, e.g. 'कल शाम 5 बजे'.",
                }
            },
            required=["preferred_time"],
        )

    def _ticket_fn(self) -> FlowsFunctionSchema:
        async def create_support_ticket(args: FlowArgs, flow_manager: FlowManager):
            issue = args["issue"]
            await self._record("support_issue", issue, f"issue raised: {issue}")
            return {
                "status": "requested",
                "note": (
                    "Issue noted for the technical team, who will contact the caller. Say it is "
                    "raised with the team, not that it is fixed."
                ),
            }, None

        return FlowsFunctionSchema(
            name="create_support_ticket",
            handler=create_support_ticket,
            description=(
                "Raise the caller's problem with the technical team. Call after they described "
                "it and agreed."
            ),
            properties={
                "issue": {"type": "string", "description": "The problem, in one sentence."}
            },
            required=["issue"],
        )
