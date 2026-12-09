"""FastAPI web server for the Calley Voice Agent Console and Telephony Streams.

Run with:
    .venv/bin/python -m calley.web_server
"""

import asyncio
import hashlib
import hmac
import json
import re
import time
from collections import defaultdict
from collections.abc import Awaitable, Callable
from pathlib import Path
from urllib.parse import parse_qs
from xml.sax.saxutils import quoteattr

import httpx
import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response
from loguru import logger
from pydantic import BaseModel, Field, ValidationError

from calley.audio_fx import OfficeAmbienceMixer
from calley.budget import budget_exceeded
from calley.config import CalleySettings
from calley.flow import SIGNUP_FOLLOWUP, SignupFollowupFlow, load_knowledge
from calley.guard import EchoGateProcessor, OutputGuardProcessor
from calley.mcp_tools import load_sarvam_mcp_tools
from calley.prompts import (
    CONVERSATION_RULES,
    FACTS_HEADING,
    FIXED_RULES_TEMPLATE,
    INBOUND_CALL_CONTEXT,
    INBOUND_OPENING_LINE,
    LEGACY_OPENING_LINES,
    OUTBOUND_CALL_CONTEXT,
    OUTBOUND_OPENING_LINE,
    VOICE_EXECUTION_RULES,
    CustomerContext,
    build_system_instruction,
)
from calley.storage import AgentSession, CallStateStore, SessionFileStore, TranscriptEntry
from calley.summarizer import analyze_call
from calley.telephony import dial_outbound
from calley.tool_runtime import (
    DEFAULT_FAILURE_NOTE,
    ToolConfig,
    ToolError,
    ToolRuntime,
    default_tools,
    parse_tools,
    render,
)
from calley.web_serializer import WebAudioFrameSerializer
from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.flows import FlowManager
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    EndFrame,
    InterimTranscriptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMRunFrame,
    LLMTextFrame,
    MetricsFrame,
    TranscriptionFrame,
    TTSSpeakFrame,
    UserStartedSpeakingFrame,
)
from pipecat.metrics.metrics import (
    LLMUsageMetricsData,
    STTUsageMetricsData,
    TTSUsageMetricsData,
)
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker, ProcessorUnusablePolicy
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.runner.utils import parse_telephony_websocket
from pipecat.serializers.exotel import ExotelFrameSerializer
from pipecat.serializers.twilio import TwilioFrameSerializer
from pipecat.services.google.llm import GoogleLLMService
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.openrouter.llm import OpenRouterLLMService
from pipecat.services.sarvam.stt import SarvamSTTService
from pipecat.services.sarvam.tts import SarvamTTSService
from pipecat.transcriptions.language import Language
from pipecat.transports.websocket.fastapi import FastAPIWebsocketParams, FastAPIWebsocketTransport
from pipecat.turns.user_start import MinWordsUserTurnStartStrategy
from pipecat.turns.user_stop import TurnAnalyzerUserTurnStopStrategy
from pipecat.turns.user_turn_completion import UserTurnCompletionConfig
from pipecat.turns.user_turn_strategies import FilterIncompleteUserTurnStrategies
from pipecat.workers.runner import WorkerRunner

load_dotenv(".env", override=True)
load_dotenv("calley/.env", override=True)

STATIC_DIR = Path(__file__).parent / "static"
session_store = SessionFileStore()
event_subscribers: dict[str, set[WebSocket]] = defaultdict(set)

app = FastAPI(title="Calley Voice Agent Console")


class CreateSessionRequest(BaseModel):
    """Request payload for creating a voice-agent session."""

    title: str = "New Voice Session"
    opening_line: str = OUTBOUND_OPENING_LINE
    instructions: str = ""
    customer_name: str = "Customer"
    phone_number: str = ""
    telephony_provider: str = "exotel"
    amount_inr: int | None = None
    due_date: str | None = None
    goal: str = "recent signup follow-up"
    flow: str = ""
    knowledge: str = ""
    input_variables: list[dict] = Field(default_factory=list)
    output_variables: list[dict] = Field(default_factory=list)
    goal_rule: dict = Field(default_factory=dict)
    tools: list[dict] | None = None
    links: list[dict] = Field(default_factory=list)
    call_settings: dict = Field(default_factory=dict)
    webhooks: dict = Field(default_factory=dict)
    language: str = "hi-IN"
    stt_model: str = "saaras:v4"
    tts_model: str = "bulbul:v4-flash"
    tts_voice: str = "shubh_hi_customer"
    llm_model: str = "google/gemini-3.5-flash-lite"


class UpdateSessionRequest(BaseModel):
    """Partial update payload for an existing session."""

    title: str | None = None
    opening_line: str | None = None
    instructions: str | None = None
    customer_name: str | None = None
    phone_number: str | None = None
    telephony_provider: str | None = None
    amount_inr: int | None = None
    due_date: str | None = None
    goal: str | None = None
    flow: str | None = None
    knowledge: str | None = None
    input_variables: list[dict] | None = None
    output_variables: list[dict] | None = None
    goal_rule: dict | None = None
    tools: list[dict] | None = None
    links: list[dict] | None = None
    call_settings: dict | None = None
    webhooks: dict | None = None
    language: str | None = None
    stt_model: str | None = None
    tts_model: str | None = None
    tts_voice: str | None = None
    llm_model: str | None = None


class DialRequest(BaseModel):
    """Outbound phone call trigger payload."""

    phone_number: str | None = None
    telephony_provider: str | None = None


async def broadcast_session_event(session_id: str, payload: dict) -> None:
    """Send a JSON event to any connected UI event subscribers for this session."""
    dead: list[WebSocket] = []
    for ws in list(event_subscribers.get(session_id, ())):
        try:
            await ws.send_json(payload)
        except Exception:
            dead.append(ws)
    for ws in dead:
        event_subscribers[session_id].discard(ws)


GOODBYE_RE = re.compile(
    r"(नमस्कार|अलविदा|दिन (?:शुभ|अच्छा) हो|namaskar|alvida|din (?:shubh|accha|achha) ho|"
    r"\bbye\b|\bgoodbye\b|have a (?:great|good|nice) day)",
    re.IGNORECASE,
)


class TranscriptObserver(BaseObserver):
    """Streams live transcripts, agent state, and usage metrics to the UI."""

    def __init__(
        self,
        session: AgentSession,
        direct_ws: WebSocket | None = None,
        on_goodbye_finished: Callable[[], Awaitable[None]] | None = None,
    ):
        """Initialize the observer for a live call."""
        super().__init__()
        self._session = session
        self._direct_ws = direct_ws
        self._on_goodbye_finished = on_goodbye_finished
        self._seen_frame_ids: set[int] = set()
        self._assistant_buffer: list[str] = []
        self._pending_hangup = False

    async def _emit(self, payload: dict) -> None:
        if self._direct_ws is not None:
            try:
                await self._direct_ws.send_json(payload)
            except Exception:
                pass
        await broadcast_session_event(self._session.session_id, payload)

    async def on_push_frame(self, data: FramePushed) -> None:
        """Capture unique pipeline frames and forward relevant UI events."""
        frame = data.frame
        if frame.id in self._seen_frame_ids:
            return
        self._seen_frame_ids.add(frame.id)

        if isinstance(frame, InterimTranscriptionFrame) and frame.text:
            await self._emit({"type": "interim_transcript", "role": "user", "text": frame.text})

        elif isinstance(frame, TranscriptionFrame) and frame.text.strip():
            text = frame.text.strip()
            if (
                self._session.transcript
                and self._session.transcript[-1].role == "user"
                and self._session.transcript[-1].text == text
            ):
                return
            entry = TranscriptEntry(role="user", text=text)
            self._session.transcript.append(entry)
            session_store.save_session(self._session)
            await self._emit(
                {
                    "type": "transcript",
                    "role": "user",
                    "text": entry.text,
                    "timestamp": entry.timestamp,
                }
            )

        elif isinstance(frame, LLMFullResponseStartFrame):
            self._assistant_buffer.clear()
            await self._emit({"type": "state", "state": "thinking"})

        elif isinstance(frame, LLMTextFrame) and frame.text:
            self._assistant_buffer.append(frame.text)
            await self._emit({"type": "assistant_delta", "text": frame.text})

        elif isinstance(frame, LLMFullResponseEndFrame):
            full_text = "".join(self._assistant_buffer).strip()
            self._assistant_buffer.clear()
            if full_text:
                if (
                    self._session.transcript
                    and self._session.transcript[-1].role == "assistant"
                    and self._session.transcript[-1].text == full_text
                ):
                    return
                entry = TranscriptEntry(role="assistant", text=full_text)
                self._session.transcript.append(entry)
                session_store.save_session(self._session)
                await self._emit(
                    {
                        "type": "transcript",
                        "role": "assistant",
                        "text": entry.text,
                        "timestamp": entry.timestamp,
                    }
                )
                # "धन्यवाद, और कुछ?" thanks the caller but still asks something.
                if (
                    len(self._session.transcript) > 1
                    and GOODBYE_RE.search(entry.text)
                    and "?" not in entry.text
                ):
                    self._pending_hangup = True

        elif isinstance(frame, UserStartedSpeakingFrame):
            self._pending_hangup = False
            await self._emit({"type": "state", "state": "listening"})

        elif isinstance(frame, BotStartedSpeakingFrame):
            await self._emit({"type": "state", "state": "speaking"})

        elif isinstance(frame, BotStoppedSpeakingFrame):
            await self._emit({"type": "state", "state": "idle"})
            if self._pending_hangup and self._on_goodbye_finished is not None:
                self._pending_hangup = False
                await self._on_goodbye_finished()

        elif isinstance(frame, MetricsFrame):
            changed = False
            for item in frame.data:
                if isinstance(item, LLMUsageMetricsData):
                    self._session.usage["llm_prompt_tokens"] += item.value.prompt_tokens
                    self._session.usage["llm_completion_tokens"] += item.value.completion_tokens
                    changed = True
                elif isinstance(item, STTUsageMetricsData):
                    self._session.usage["stt_seconds"] += item.value.audio_seconds
                    changed = True
                elif isinstance(item, TTSUsageMetricsData):
                    self._session.usage["tts_characters"] += item.value
                    changed = True
            if changed:
                session_store.save_session(self._session)
                await self._emit({"type": "usage", "usage": self._session.usage})


def _resolve_language(code: str) -> Language:
    try:
        return Language(code)
    except ValueError:
        return Language.HI_IN


async def _over_budget(settings: CalleySettings) -> bool:
    return await budget_exceeded(settings.openrouter_api_key, settings.openrouter_budget_usd)


# A factual support call: low temperature keeps the agent on its facts. Brevity comes
# from the prompt; the token cap only stops a runaway reply, and Devanagari costs
# more tokens per word.
_TEMPERATURE = 0.3
_MAX_TOKENS = 200


class CallSettings(BaseModel):
    """Per-agent call handling, stored as ``AgentSession.call_settings``."""

    # Seconds of caller silence before each nudge; after the last nudge the agent
    # says ``hangup_message`` and ends the call.
    idle_timeout_secs: float = Field(default=7.0, ge=3, le=60)
    nudge_messages: list[str] = Field(default_factory=lambda: ["हेलो, आवाज़ आ रही है?"])
    hangup_message: str = "लगता है line में दिक्कत है, मैं बाद में call करता हूँ। धन्यवाद।"
    max_call_minutes: float = Field(default=10, ge=1, le=60)
    max_call_message: str = "हमारा समय पूरा हो गया, team आपसे आगे बात कर लेगी। धन्यवाद।"
    tts_pace: float = Field(default=0.95, ge=0.5, le=2.0)
    ambience_volume: float = Field(default=0.03, ge=0, le=0.2)


def _call_settings(session: AgentSession) -> CallSettings:
    try:
        return CallSettings(**session.call_settings)
    except ValidationError:
        logger.warning(f"Invalid call settings on {session.session_id}; using defaults")
        return CallSettings()


def _build_llm(settings: CalleySettings, model_name: str, system_instruction: str):
    # With an OpenRouter key, sessions saved with a bare Gemini/OpenAI model name
    # run on the configured OpenRouter default instead.
    if settings.openrouter_api_key and "/" not in model_name:
        logger.info(f"Model '{model_name}' routed to OpenRouter as '{settings.llm_model}'")
        model_name = settings.llm_model
    if "/" in model_name:
        if not settings.openrouter_api_key:
            raise ValueError("Missing OPENROUTER_API_KEY in calley/.env")
        return OpenRouterLLMService(
            api_key=settings.openrouter_api_key,
            settings=OpenRouterLLMService.Settings(
                model=model_name,
                system_instruction=system_instruction,
                max_tokens=_MAX_TOKENS,
                temperature=_TEMPERATURE,
            ),
        )
    if model_name.startswith("gemini"):
        if not settings.google_api_key:
            raise ValueError("Missing GOOGLE_API_KEY in calley/.env")
        return GoogleLLMService(
            api_key=settings.google_api_key,
            settings=GoogleLLMService.Settings(
                model=model_name,
                system_instruction=system_instruction,
                max_tokens=_MAX_TOKENS,
                temperature=_TEMPERATURE,
            ),
        )
    if not settings.openai_api_key:
        raise ValueError("Missing OPENAI_API_KEY in calley/.env")
    return OpenAILLMService(
        api_key=settings.openai_api_key,
        settings=OpenAILLMService.Settings(
            model=model_name,
            system_instruction=system_instruction,
            max_tokens=_MAX_TOKENS,
            temperature=_TEMPERATURE,
        ),
    )


# Female voices that earlier sessions defaulted to; the persona "Rahul" is male.
_LEGACY_VOICES = ("kavya_hi_conversational",)


def _session_voice(session: AgentSession, settings: CalleySettings) -> str:
    voice = session.tts_voice or settings.sarvam_tts_voice
    if not voice or voice in _LEGACY_VOICES:
        return "shubh_hi_customer"
    return voice


def _default_instructions() -> str:
    return FIXED_RULES_TEMPLATE.format(
        agent_name="Rahul",
        company_name="Calley",
        user_name="{user_name}",
    )


def _customer_context(session: AgentSession) -> CustomerContext:
    return CustomerContext(
        lead_id=session.session_id,
        name=session.customer_name,
        amount_inr=session.amount_inr,
        due_date=session.due_date,
        goal=session.goal,
    )


def variable_values(session: AgentSession) -> dict[str, str]:
    """Values for ``{key}`` placeholders in the prompt and opening line."""
    customer = _customer_context(session)
    values = {
        "user_name": customer.name or "there",
        "customer_name": customer.name or "there",
        "agent_name": customer.agent_name,
        "company_name": customer.company_name,
    }
    for variable in session.input_variables:
        if variable.get("key"):
            values[variable["key"]] = str(variable.get("value", ""))
    return values


def build_call_instruction(session: AgentSession) -> str:
    """Build the system instruction for a free-form call.

    The agent owner's instructions come first, then the facts the agent may state,
    the links it can send, the voice and truth rules every agent follows, and the
    details of this call.
    """
    customer = _customer_context(session)
    values = variable_values(session)
    if session.instructions.strip():
        details = [f"- Name: {customer.name}"]
        if session.phone_number:
            details.append(f"- Phone: {session.phone_number}")
        if customer.goal:
            details.append(f"- Goal: {customer.goal}")
        if customer.amount_inr is not None:
            details.append(f"- Amount (INR): {customer.amount_inr}")
        if customer.due_date:
            details.append(f"- Date: {customer.due_date}")
        details += [
            f"- {v['key']}: {v.get('value', '')}"
            for v in session.input_variables
            if v.get("key") and v.get("send_to_llm", True)
        ]
        parts = [render(session.instructions, values)]
        if session.knowledge.strip():
            parts.append(f"{FACTS_HEADING}\n{render(session.knowledge.strip(), values)}")
        links = [link for link in session.links if link.get("name") and link.get("url")]
        if links:
            parts.append(
                "Links you can send with a message tool (by name; never read a link aloud):\n"
                + "\n".join(f"- {link['name']}: {link.get('description', '')}" for link in links)
            )
        parts += [VOICE_EXECUTION_RULES, "Call details:\n" + "\n".join(details)]
        instruction = "\n\n".join(parts)
    else:
        instruction = build_system_instruction(customer)
    context = INBOUND_CALL_CONTEXT if session.direction == "inbound" else OUTBOUND_CALL_CONTEXT
    return instruction + "\n\n" + context.format(name=customer.name or "the customer")


def _signature(secret: str, body: bytes) -> str:
    return hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()


async def _post_webhook(url: str, secret: str, payload: dict, timeout: float) -> httpx.Response:
    body = json.dumps(payload, ensure_ascii=False, default=str).encode()
    headers = {"content-type": "application/json"}
    if secret:
        headers["x-calley-signature"] = _signature(secret, body)
    async with httpx.AsyncClient(timeout=timeout) as client:
        return await client.post(url, content=body, headers=headers)


async def _run_on_start_hook(session: AgentSession) -> None:
    """Fetch per-call variables from the owner's system before the agent speaks.

    The hook gets the call's phone number and direction and may answer with a flat
    JSON object; its keys become input variables for this call.
    """
    url = (session.webhooks or {}).get("on_start_url", "").strip()
    if not url:
        return
    try:
        resp = await _post_webhook(
            url,
            session.webhooks.get("secret", ""),
            {
                "event": "call.starting",
                "session_id": session.session_id,
                "phone_number": session.phone_number,
                "direction": session.direction,
                "variables": {
                    v["key"]: v.get("value") for v in session.input_variables if v.get("key")
                },
            },
            timeout=3.0,
        )
        data = resp.json() if resp.status_code < 400 else {}
    except Exception as exc:
        logger.warning(f"on_start hook failed for {session.session_id}: {exc}")
        return
    if not isinstance(data, dict):
        return
    existing = {v.get("key"): v for v in session.input_variables}
    for key, value in data.items():
        if not isinstance(value, (str, int, float, bool)) or not re.fullmatch(
            r"[a-zA-Z_]\w*", str(key)
        ):
            continue
        if key in existing:
            existing[key]["value"] = str(value)
        else:
            session.input_variables.append({"key": key, "value": str(value), "send_to_llm": True})


async def _run_on_end_hook(
    session: AgentSession, call_transcript: list, duration_secs: int
) -> None:
    url = (session.webhooks or {}).get("on_end_url", "").strip()
    if not url:
        return
    payload = {
        "event": "call.ended",
        "session_id": session.session_id,
        "call_sid": session.call_sid,
        "phone_number": session.phone_number,
        "direction": session.direction,
        "duration_secs": duration_secs,
        "summary": session.summary,
        "outputs": session.outputs,
        "goal_achieved": session.goal_achieved,
        "captured_details": session.captured_details,
        "tool_log": session.tool_log,
        "transcript": [t.model_dump() for t in call_transcript],
    }
    for attempt in range(3):
        try:
            resp = await _post_webhook(url, session.webhooks.get("secret", ""), payload, 10.0)
            if resp.status_code < 500:
                return
        except Exception as exc:
            logger.warning(f"on_end hook attempt {attempt + 1} failed: {exc}")
        await asyncio.sleep(2**attempt)


async def _publish_captured(session: AgentSession) -> None:
    session_store.save_session(session)
    await broadcast_session_event(
        session.session_id,
        {
            "type": "details_updated",
            "customer_name": session.customer_name,
            "captured_details": session.captured_details,
        },
    )


async def _run_pipeline_session(
    *,
    websocket: WebSocket,
    session: AgentSession,
    serializer,
    sample_rate: int,
    direct_ws_events: WebSocket | None,
) -> None:
    settings = CalleySettings()
    language = _resolve_language(session.language)
    call_settings = _call_settings(session)
    call_started = time.monotonic()
    transcript_start = len(session.transcript)
    # Captured details, tool log and analysis describe the latest call only.
    session.captured_details = {}
    session.tool_log = []
    session.outputs = {}
    session.goal_achieved = None
    session.summary = ""
    await _run_on_start_hook(session)
    customer = _customer_context(session)
    inbound = session.direction == "inbound"
    if not inbound and session.opening_line in (*LEGACY_OPENING_LINES, ""):
        session.opening_line = OUTBOUND_OPENING_LINE
    system_instruction = build_call_instruction(session)
    flow: SignupFollowupFlow | None = None
    if session.flow == SIGNUP_FOLLOWUP and not inbound:
        flow = SignupFollowupFlow(
            customer_name=customer.name,
            knowledge=load_knowledge(session.knowledge),
            captured=session.captured_details,
            on_captured=lambda: _publish_captured(session),
        )
        system_instruction = flow.role_message()

    store = CallStateStore(settings.redis_url)
    await store.connect()

    transport = FastAPIWebsocketTransport(
        websocket=websocket,
        params=FastAPIWebsocketParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            audio_out_mixer=(
                OfficeAmbienceMixer(volume=call_settings.ambience_volume)
                if call_settings.ambience_volume > 0
                else None
            ),
            serializer=serializer,
        ),
    )

    # codemix keeps English words in Latin script ("demo", "upload"), which the LLM
    # reads far better than the same words transliterated into Devanagari.
    stt = SarvamSTTService(
        api_key=settings.sarvam_api_key,
        sample_rate=sample_rate,
        mode="codemix",
        settings=SarvamSTTService.Settings(
            model=session.stt_model,
            language=language,
        ),
    )

    llm = _build_llm(settings, session.llm_model, system_instruction)
    # A flow registers each stage's own tools as the call moves through it.
    free_form_tools: list = []
    if flow is None:
        runtime = ToolRuntime(
            session=session, settings=settings, on_captured=lambda: _publish_captured(session)
        )
        free_form_tools = runtime.schemas() + await load_sarvam_mcp_tools(settings)

    echo_gate = EchoGateProcessor(tail_secs=0.4)

    tts = SarvamTTSService(
        api_key=settings.sarvam_api_key,
        sample_rate=sample_rate,
        settings=SarvamTTSService.Settings(
            model=session.tts_model or settings.sarvam_tts_model,
            voice=_session_voice(session, settings),
            language=language,
            min_buffer_size=30,
            pace=call_settings.tts_pace,
            enable_preprocessing=True,
        ),
    )

    # Each call is a new conversation: earlier calls stay in the saved transcript for
    # the console, but the model only sees this call.
    initial_messages: list[dict] = []
    context = (
        LLMContext(messages=initial_messages, tools=free_form_tools)
        if free_form_tools
        else LLMContext(messages=initial_messages)
    )
    guard = OutputGuardProcessor(context=context)
    aggregators = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            vad_analyzer=SileroVADAnalyzer(
                params=VADParams(
                    confidence=0.75,
                    start_secs=0.25,
                    # Short VAD silence; Smart Turn decides whether the caller is done.
                    stop_secs=0.2,
                    # Browser mics (noise-suppressed, 16 kHz) run much quieter than phone lines.
                    min_volume=0.6 if sample_rate == 8000 else 0.3,
                )
            ),
            # Smart Turn proposes the end of the caller's turn from audio; the LLM then
            # confirms the thought is complete, so Hindi fillers ("लाइक", "जो", "मतलब")
            # keep the turn open instead of drawing a new question.
            user_turn_strategies=FilterIncompleteUserTurnStrategies(
                # A new turn needs a transcribed word and cancels the reply still being
                # prepared, so a caller speaking in pieces gets one answer, not one per
                # piece. While the bot speaks it takes three words, so "हाँ जी" doesn't
                # cut it off.
                start=[MinWordsUserTurnStartStrategy(min_words=3)],
                stop=[TurnAnalyzerUserTurnStopStrategy(turn_analyzer=LocalSmartTurnAnalyzerV3())],
                config=UserTurnCompletionConfig(
                    incomplete_short_timeout=3.0,
                    incomplete_long_timeout=6.0,
                ),
            ),
            user_idle_timeout=call_settings.idle_timeout_secs,
        ),
    )
    user_aggregator, assistant_aggregator = aggregators

    pipeline = Pipeline(
        [
            transport.input(),
            echo_gate,
            stt,
            user_aggregator,
            llm,
            guard,
            tts,
            transport.output(),
            assistant_aggregator,
        ]
    )

    worker_ref: list[PipelineWorker] = []

    async def _hangup_after_goodbye() -> None:
        logger.info(f"Auto-ending call after goodbye session_id={session.session_id}")
        if worker_ref:
            await worker_ref[0].queue_frames([EndFrame()])

    observer = TranscriptObserver(
        session,
        direct_ws=direct_ws_events,
        on_goodbye_finished=_hangup_after_goodbye,
    )
    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(
            audio_in_sample_rate=sample_rate,
            audio_out_sample_rate=sample_rate,
            enable_metrics=True,
            enable_usage_metrics=True,
        ),
        observers=[observer],
        processor_unusable_policy=ProcessorUnusablePolicy.END,
    )
    worker_ref.append(worker)

    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)

    flow_manager = (
        FlowManager(
            worker=worker,
            llm=llm,
            context_aggregator=aggregators,
            transport=transport,
            global_functions=flow.global_functions(),
        )
        if flow is not None
        else None
    )

    idle_checks = 0

    @user_aggregator.event_handler("on_user_turn_started")
    async def on_user_turn_started(aggregator, strategy):
        nonlocal idle_checks
        idle_checks = 0

    @user_aggregator.event_handler("on_user_turn_idle")
    async def on_user_turn_idle(aggregator):
        nonlocal idle_checks
        nudges = [m for m in call_settings.nudge_messages if m.strip()]
        if idle_checks < len(nudges):
            await worker.queue_frames([TTSSpeakFrame(text=nudges[idle_checks])])
            idle_checks += 1
            return
        logger.info(f"Ending silent call session_id={session.session_id}")
        goodbye = TTSSpeakFrame(text=call_settings.hangup_message)
        goodbye.interruptible = False
        await worker.queue_frames([goodbye, EndFrame()])

    async def end_at_time_limit() -> None:
        await asyncio.sleep(call_settings.max_call_minutes * 60)
        logger.info(f"Call reached its time limit session_id={session.session_id}")
        goodbye = TTSSpeakFrame(text=call_settings.max_call_message)
        goodbye.interruptible = False
        await worker.queue_frames([goodbye, EndFrame()])

    time_limit = asyncio.create_task(end_at_time_limit())

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        logger.info(f"Call connected session_id={session.session_id}")
        session.call_status = "connected"
        session_store.save_session(session)
        await store.set_live_state(
            session.session_id, {"status": "connected", "lead_id": customer.lead_id}
        )
        await broadcast_session_event(
            session.session_id, {"type": "call_status", "status": "connected"}
        )
        opening = render(session.opening_line or "", variable_values(session)).strip()
        if flow_manager is not None:
            # With no opening line, the first stage greets the caller itself.
            await flow_manager.initialize(flow.initial_node(greet=not opening))
            if not opening:
                return
        if opening:
            context.add_message({"role": "assistant", "content": opening})
            entry = TranscriptEntry(role="assistant", text=opening)
            session.transcript.append(entry)
            session_store.save_session(session)
            await observer._emit(
                {
                    "type": "transcript",
                    "role": "assistant",
                    "text": entry.text,
                    "timestamp": entry.timestamp,
                }
            )
            await worker.queue_frames([TTSSpeakFrame(text=opening)])
        elif not initial_messages:
            context.add_message(
                {
                    "role": "developer",
                    "content": "Greet the customer briefly in Hindi/Hinglish and state the purpose of the call.",
                }
            )
            await worker.queue_frames([LLMRunFrame()])

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        logger.info(f"Call disconnected session_id={session.session_id}")
        session.call_status = "ended"
        session_store.save_session(session)
        await broadcast_session_event(
            session.session_id, {"type": "call_status", "status": "ended"}
        )
        await store.close()
        await runner.cancel()

    try:
        await runner.run()
    except WebSocketDisconnect:
        logger.info(f"WebSocket disconnected session_id={session.session_id}")
    except asyncio.CancelledError:
        pass
    finally:
        time_limit.cancel()
        session.call_status = "ended"
        call_transcript = session.transcript[transcript_start:]
        if call_transcript:
            analysis = await analyze_call(
                settings, session.model_copy(update={"transcript": call_transcript})
            )
            session.summary = analysis.get("summary", "")
            session.outputs = {
                **analysis.get("outputs", {}),
                "flags": analysis.get("flags", {}),
                "open_questions": analysis.get("open_questions", []),
            }
            session.goal_achieved = analysis.get("goal_achieved")
        session_store.save_session(session)
        await _run_on_end_hook(session, call_transcript, int(time.monotonic() - call_started))
        await broadcast_session_event(
            session.session_id, {"type": "call_status", "status": "ended"}
        )
        if session.summary:
            await broadcast_session_event(
                session.session_id,
                {
                    "type": "call_summary",
                    "summary": session.summary,
                    "captured_details": session.captured_details,
                    "outputs": session.outputs,
                    "goal_achieved": session.goal_achieved,
                    "tool_log": session.tool_log,
                },
            )
        await store.close()
        try:
            await websocket.close()
        except Exception:
            pass


@app.get("/")
async def index():
    """Serve the Voice Agent Console UI."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/config")
async def get_config():
    """Return available models, voices, languages, and default instructions."""
    return {
        "default_opening_line": OUTBOUND_OPENING_LINE,
        "default_instructions": _default_instructions(),
        "default_call_settings": CallSettings().model_dump(),
        "default_tools": default_tools(),
        "whatsapp_ready": bool(CalleySettings().twilio_whatsapp_from),
        "languages": [
            {"code": "hi-IN", "label": "Hindi (hi-IN)"},
            {"code": "en-IN", "label": "English India (en-IN)"},
            {"code": "ta-IN", "label": "Tamil (ta-IN)"},
            {"code": "te-IN", "label": "Telugu (te-IN)"},
            {"code": "bn-IN", "label": "Bengali (bn-IN)"},
            {"code": "mr-IN", "label": "Marathi (mr-IN)"},
            {"code": "gu-IN", "label": "Gujarati (gu-IN)"},
            {"code": "kn-IN", "label": "Kannada (kn-IN)"},
            {"code": "ml-IN", "label": "Malayalam (ml-IN)"},
            {"code": "pa-IN", "label": "Punjabi (pa-IN)"},
        ],
        "telephony_providers": [
            {"code": "exotel", "label": "Exotel (8 kHz)"},
            {"code": "twilio", "label": "Twilio (Backup)"},
        ],
        "stt_models": ["saaras:v4", "saaras:v3"],
        "tts_models": ["bulbul:v4-flash", "bulbul:v3"],
        "tts_voices": [
            "shubh_hi_customer",
            "kavya_hi_conversational",
            "rahul_hi_conversational",
            "aditya_hi_conversational",
            "ritu_hi_customer",
            "simran_hi_assistant",
            "sanchita_hi_assistant",
            "ishita_enhi_customer",
            "simran_enhi_customer",
            "shubh_hi_customer",
            "priya_hi_recovery",
            "shubh",
            "aditya",
            "ritu",
            "priya",
        ],
        "llm_models": [
            "google/gemini-3.5-flash-lite",
            "openai/gpt-4.1-mini",
            "openai/gpt-4o-mini",
            "openai/gpt-4.1-nano",
            "openai/gpt-4.1",
            "gemini-3.5-flash-lite",
            "gemini-3.6-flash",
            "gpt-4.1-mini",
            "gpt-4o-mini",
            "gpt-4.1-nano",
        ],
    }


@app.get("/api/sessions")
async def list_sessions():
    """List all saved sessions for restoring instructions and transcripts."""
    return [s.model_dump() for s in session_store.list_sessions()]


@app.post("/api/sessions")
async def create_session(req: CreateSessionRequest):
    """Create and persist a new voice-agent session."""
    session = AgentSession(
        title=req.title,
        opening_line=req.opening_line,
        instructions=req.instructions or _default_instructions(),
        customer_name=req.customer_name,
        phone_number=req.phone_number,
        telephony_provider=req.telephony_provider,
        amount_inr=req.amount_inr,
        due_date=req.due_date,
        goal=req.goal,
        flow=req.flow,
        knowledge=req.knowledge,
        input_variables=req.input_variables,
        output_variables=req.output_variables,
        goal_rule=req.goal_rule,
        tools=req.tools if req.tools is not None else default_tools(),
        links=req.links,
        call_settings=req.call_settings,
        webhooks=req.webhooks,
        language=req.language,
        stt_model=req.stt_model,
        tts_model=req.tts_model,
        tts_voice=req.tts_voice,
        llm_model=req.llm_model,
    )
    return session_store.save_session(session).model_dump()


@app.get("/api/sessions/{session_id}")
async def get_session(session_id: str):
    """Restore a saved session (instructions, settings, and transcript)."""
    session = session_store.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    return session.model_dump()


@app.patch("/api/sessions/{session_id}")
async def update_session(session_id: str, req: UpdateSessionRequest):
    """Update instructions or settings on an existing session."""
    session = session_store.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    updates = req.model_dump(exclude_unset=True)
    try:
        if updates.get("tools") is not None:
            updates["tools"] = [tool.model_dump() for tool in parse_tools(updates["tools"])]
        if updates.get("call_settings") is not None:
            updates["call_settings"] = CallSettings(**updates["call_settings"]).model_dump()
    except (ValidationError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    for field_name, value in updates.items():
        setattr(session, field_name, value)
    return session_store.save_session(session).model_dump()


class ToolTestRequest(BaseModel):
    """A tool to try from the console, with sample arguments."""

    tool: dict
    args: dict = Field(default_factory=dict)
    dry_run: bool = True
    # Unsaved values from the console, used in place of the saved ones.
    input_variables: list[dict] | None = None
    links: list[dict] | None = None
    phone_number: str | None = None


@app.post("/api/sessions/{session_id}/tools/test")
async def test_tool(session_id: str, req: ToolTestRequest):
    """Run one tool outside a call: a dry run shows the request, otherwise it runs for real."""
    session = session_store.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    try:
        tool = ToolConfig(**req.tool)
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    missing = [p.name for p in tool.params if p.required and p.name not in req.args]
    if missing:
        raise HTTPException(status_code=422, detail=f"Missing test values: {', '.join(missing)}")
    trial = session.model_copy(deep=True)
    if req.input_variables is not None:
        trial.input_variables = req.input_variables
    if req.links is not None:
        trial.links = req.links
    if req.phone_number:
        trial.phone_number = req.phone_number
    runtime = ToolRuntime(session=trial, settings=CalleySettings())
    started = time.monotonic()
    try:
        output = await asyncio.wait_for(
            runtime.execute(tool, req.args, dry_run=req.dry_run), timeout=tool.timeout_secs
        )
    except (TimeoutError, ToolError, httpx.HTTPError) as exc:
        return {
            "ok": False,
            "error": "Timed out" if isinstance(exc, asyncio.TimeoutError) else str(exc),
            "agent_would_say": tool.failure_message.strip() or DEFAULT_FAILURE_NOTE,
            "latency_ms": int((time.monotonic() - started) * 1000),
        }
    return {
        "ok": True,
        "output": output,
        "agent_instruction": runtime.result_note(tool, req.args, output),
        "latency_ms": int((time.monotonic() - started) * 1000),
    }


@app.delete("/api/sessions/{session_id}")
async def delete_session(session_id: str):
    """Delete a saved session."""
    if not session_store.delete_session(session_id):
        raise HTTPException(status_code=404, detail="Session not found")
    return {"deleted": True}


@app.post("/api/sessions/{session_id}/dial")
async def dial_session(session_id: str, req: DialRequest):
    """Trigger an outbound phone call via Exotel or Twilio for this session."""
    session = session_store.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    to_number = (req.phone_number or session.phone_number or "").strip()
    provider = (req.telephony_provider or session.telephony_provider or "exotel").strip()
    if not to_number:
        raise HTTPException(status_code=400, detail="Enter a phone number to dial.")

    session.phone_number = to_number
    session.telephony_provider = provider
    # We place this call: the agent opens with our outbound line.
    session.direction = "outbound"
    if session.opening_line in (INBOUND_OPENING_LINE, *LEGACY_OPENING_LINES, ""):
        session.opening_line = OUTBOUND_OPENING_LINE
    settings = CalleySettings()
    if await _over_budget(settings):
        raise HTTPException(status_code=402, detail="OpenRouter budget reached; call not placed.")

    try:
        result = await dial_outbound(settings, provider, to_number, session_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except httpx.HTTPStatusError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"{provider} API error ({exc.response.status_code}): {exc.response.text}",
        ) from exc

    session.call_sid = result.call_sid
    session.call_status = result.status
    session_store.save_session(session)
    return session.model_dump()


@app.post("/twilio/incoming")
async def twilio_incoming(request: Request):
    """Answer an inbound Twilio call by streaming it to a new agent session.

    Set this URL (``https://<public host>/twilio/incoming``) as the Twilio number's
    voice webhook. The stream URL is built from the host Twilio reached us on.
    """
    form = {k: v[0] for k, v in parse_qs((await request.body()).decode()).items()}
    caller = form.get("From", "")
    if await _over_budget(CalleySettings()):
        return Response(
            content='<?xml version="1.0" encoding="UTF-8"?><Response><Hangup/></Response>',
            media_type="application/xml",
        )
    session = session_store.save_session(
        AgentSession(
            title=f"Inbound call {caller}".strip(),
            opening_line=INBOUND_OPENING_LINE,
            instructions=_default_instructions(),
            phone_number=caller,
            telephony_provider="twilio",
            call_sid=form.get("CallSid", ""),
            call_status="inbound",
            direction="inbound",
            goal="inbound inquiry: find out why they called and help",
            flow="",
        )
    )
    host = request.headers.get("x-forwarded-host") or request.headers.get("host", "")
    stream_url = f"wss://{host}/ws/telephony/{session.session_id}"
    logger.info(f"Inbound Twilio call from {caller} -> session {session.session_id}")
    twiml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        f"<Response><Connect><Stream url={quoteattr(stream_url)} /></Connect></Response>"
    )
    return Response(content=twiml, media_type="application/xml")


@app.websocket("/ws/events/{session_id}")
async def websocket_events(websocket: WebSocket, session_id: str):
    """Subscribe a browser tab to live transcript & state events for a telephony call."""
    await websocket.accept()
    event_subscribers[session_id].add(websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        event_subscribers[session_id].discard(websocket)


@app.websocket("/ws/call/{session_id}")
async def websocket_call(websocket: WebSocket, session_id: str):
    """Run a live browser 16 kHz WebSocket voice session."""
    await websocket.accept()
    if await _over_budget(CalleySettings()):
        await websocket.close(code=1008, reason="OpenRouter budget reached")
        return
    session = session_store.get_session(session_id)
    if not session:
        session = session_store.save_session(
            AgentSession(session_id=session_id, instructions=_default_instructions())
        )
    await _run_pipeline_session(
        websocket=websocket,
        session=session,
        serializer=WebAudioFrameSerializer(),
        sample_rate=16000,
        direct_ws_events=websocket,
    )


@app.websocket("/ws/telephony/{session_id}")
async def websocket_telephony(websocket: WebSocket, session_id: str):
    """Handle an incoming Exotel or Twilio 8 kHz media stream WebSocket."""
    await websocket.accept()
    if await _over_budget(CalleySettings()):
        await websocket.close(code=1008, reason="OpenRouter budget reached")
        return
    session = session_store.get_session(session_id)
    if not session:
        session = session_store.save_session(
            AgentSession(session_id=session_id, instructions=_default_instructions())
        )

    transport_type, call_data = await parse_telephony_websocket(websocket)
    settings = CalleySettings()
    if transport_type == "exotel":
        serializer = ExotelFrameSerializer(
            stream_sid=call_data["stream_id"],
            call_sid=call_data["call_id"],
        )
    elif transport_type == "twilio":
        serializer = TwilioFrameSerializer(
            stream_sid=call_data["stream_id"],
            call_sid=call_data["call_id"],
            account_sid=settings.twilio_account_sid,
            auth_token=settings.twilio_auth_token,
        )
    else:
        await websocket.close(code=1008, reason=f"Unsupported telephony stream: {transport_type}")
        return

    session.call_sid = str(call_data.get("call_id", session.call_sid))
    session_store.save_session(session)

    await _run_pipeline_session(
        websocket=websocket,
        session=session,
        serializer=serializer,
        sample_rate=8000,
        direct_ws_events=None,
    )


if __name__ == "__main__":
    uvicorn.run("calley.web_server:app", host="0.0.0.0", port=7860, reload=False)
