"""FastAPI web server for the Calley Voice Agent Console and Telephony Streams.

Run with:
    .venv/bin/python -m calley.web_server
"""

import asyncio
from collections import defaultdict
from pathlib import Path

import httpx
import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from loguru import logger
from pydantic import BaseModel

from calley.audio_fx import OfficeAmbienceMixer, ThinkingFillerProcessor
from calley.config import CalleySettings
from calley.guard import EchoGateProcessor, OutputGuardProcessor
from calley.mcp_tools import load_sarvam_mcp_tools
from calley.prompts import FIXED_RULES_TEMPLATE, CustomerContext, build_system_instruction
from calley.storage import AgentSession, CallStateStore, SessionFileStore, TranscriptEntry
from calley.telephony import dial_outbound
from calley.tools import (
    end_call,
    save_customer_details as _save_customer_details,
    schedule_callback as _schedule_callback,
    send_payment_link,
    transfer_to_human,
)
from calley.web_serializer import WebAudioFrameSerializer
from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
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
from pipecat.services.sarvam.stt import SarvamSTTService
from pipecat.services.sarvam.tts import SarvamTTSService
from pipecat.transcriptions.language import Language
from pipecat.transports.websocket.fastapi import FastAPIWebsocketParams, FastAPIWebsocketTransport
from pipecat.turns.user_start import VADUserTurnStartStrategy
from pipecat.turns.user_stop import SpeechTimeoutUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import UserTurnStrategies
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
    opening_line: str = (
        "Namaste, main Rahul bol raha hoon. Kya abhi aapke paas ek minute hai baat karne ke liye?"
    )
    instructions: str = ""
    customer_name: str = "Customer"
    phone_number: str = ""
    telephony_provider: str = "exotel"
    amount_inr: int | None = None
    due_date: str | None = None
    goal: str = "recent signup follow-up"
    language: str = "hi-IN"
    stt_model: str = "saaras:v4"
    tts_model: str = "bulbul:v4-flash"
    tts_voice: str = "kavya_hi_conversational"
    llm_model: str = "gemini-3.5-flash-lite"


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


class TranscriptObserver(BaseObserver):
    """Streams live transcripts, agent state, and usage metrics to the UI."""

    def __init__(self, session: AgentSession, direct_ws: WebSocket | None = None):
        """Initialize the observer for a live call."""
        super().__init__()
        self._session = session
        self._direct_ws = direct_ws
        self._seen_frame_ids: set[int] = set()
        self._assistant_buffer: list[str] = []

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

        elif isinstance(frame, UserStartedSpeakingFrame):
            await self._emit({"type": "state", "state": "listening"})

        elif isinstance(frame, BotStartedSpeakingFrame):
            await self._emit({"type": "state", "state": "speaking"})

        elif isinstance(frame, BotStoppedSpeakingFrame):
            await self._emit({"type": "state", "state": "idle"})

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


def _build_llm(settings: CalleySettings, model_name: str, system_instruction: str):
    if model_name.startswith("gemini"):
        if not settings.google_api_key:
            raise ValueError("Missing GOOGLE_API_KEY in calley/.env")
        return GoogleLLMService(
            api_key=settings.google_api_key,
            settings=GoogleLLMService.Settings(
                model=model_name,
                system_instruction=system_instruction,
                max_tokens=130,
                temperature=0.85,
            ),
        )
    if not settings.openai_api_key:
        raise ValueError("Missing OPENAI_API_KEY in calley/.env")
    return OpenAILLMService(
        api_key=settings.openai_api_key,
        settings=OpenAILLMService.Settings(
            model=model_name,
            system_instruction=system_instruction,
            max_tokens=150,
        ),
    )


def _default_instructions() -> str:
    return FIXED_RULES_TEMPLATE.format(
        agent_name="Rahul",
        company_name="Calley",
        user_name="{user_name}",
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
    customer = CustomerContext(
        lead_id=session.session_id,
        name=session.customer_name,
        amount_inr=session.amount_inr,
        due_date=session.due_date,
        goal=session.goal,
    )
    rendered_instructions = (
        session.instructions.replace("{user_name}", customer.name or "there")
        .replace("{agent_name}", customer.agent_name)
        .replace("{company_name}", customer.company_name)
    )
    system_instruction = (
        f"{rendered_instructions}\n\n"
        f"Customer details:\n"
        f"- Name: {customer.name}\n"
        + (f"- Phone: {session.phone_number}\n" if session.phone_number else "")
        + (f"- Goal: {customer.goal}\n" if customer.goal else "")
        + (f"- Amount (INR): {customer.amount_inr}\n" if customer.amount_inr is not None else "")
        + (f"- Date: {customer.due_date}\n" if customer.due_date else "")
        if session.instructions.strip()
        else build_system_instruction(customer)
    )

    store = CallStateStore(settings.redis_url)
    await store.connect()

    transport = FastAPIWebsocketTransport(
        websocket=websocket,
        params=FastAPIWebsocketParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            audio_out_mixer=OfficeAmbienceMixer(volume=0.055),
            serializer=serializer,
        ),
    )

    stt = SarvamSTTService(
        api_key=settings.sarvam_api_key,
        sample_rate=sample_rate,
        settings=SarvamSTTService.Settings(
            model=session.stt_model,
            language=language,
        ),
    )

    async def save_customer_details(
        params,
        name: str = "",
        email: str = "",
        notes: str = "",
    ):
        """Save customer contact details collected during the call.

        Args:
            name: Customer's full name if provided.
            email: Customer's email address if provided.
            notes: Brief summary of their requirement or inquiry.
        """
        if name.strip():
            session.customer_name = name.strip()
            session.captured_details["name"] = name.strip()
        if email.strip():
            session.captured_details["email"] = email.strip()
        if notes.strip():
            session.captured_details["notes"] = notes.strip()
        session_store.save_session(session)
        await broadcast_session_event(
            session.session_id,
            {
                "type": "details_updated",
                "customer_name": session.customer_name,
                "captured_details": session.captured_details,
            },
        )
        await _save_customer_details(params, name=name, email=email, notes=notes)

    async def schedule_callback(params, lead_id: str, preferred_time: str):
        """Schedule a callback for the customer at their requested time.

        Args:
            lead_id: The CRM lead identifier for the current call.
            preferred_time: Requested date/time in natural language or ISO format.
        """
        session.captured_details["callback_time"] = preferred_time
        session_store.save_session(session)
        await broadcast_session_event(
            session.session_id,
            {
                "type": "details_updated",
                "customer_name": session.customer_name,
                "captured_details": session.captured_details,
            },
        )
        await _schedule_callback(params, lead_id=lead_id, preferred_time=preferred_time)

    llm = _build_llm(settings, session.llm_model, system_instruction)
    llm.register_direct_function(send_payment_link)
    llm.register_direct_function(schedule_callback)
    llm.register_direct_function(transfer_to_human)
    llm.register_direct_function(save_customer_details)
    llm.register_direct_function(end_call)
    mcp_tools = await load_sarvam_mcp_tools(settings, llm)

    echo_gate = EchoGateProcessor(tail_secs=0.4)
    guard = OutputGuardProcessor()
    thinking_filler = ThinkingFillerProcessor(delay_secs=0.45)

    tts = SarvamTTSService(
        api_key=settings.sarvam_api_key,
        sample_rate=sample_rate,
        settings=SarvamTTSService.Settings(
            model=session.tts_model or settings.sarvam_tts_model,
            voice=session.tts_voice or settings.sarvam_tts_voice or "kavya_hi_conversational",
            language=language,
            min_buffer_size=30,
            pace=1.05,
            enable_preprocessing=True,
        ),
    )

    initial_messages = [
        {"role": entry.role, "content": entry.text}
        for entry in session.transcript
        if entry.role in ("user", "assistant")
    ]
    context = LLMContext(
        messages=initial_messages,
        tools=[
            send_payment_link,
            schedule_callback,
            transfer_to_human,
            save_customer_details,
            end_call,
            *mcp_tools,
        ],
    )
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            vad_analyzer=SileroVADAnalyzer(
                params=VADParams(
                    confidence=0.75,
                    start_secs=0.25,
                    stop_secs=0.60,
                    min_volume=0.6,
                )
            ),
            user_turn_strategies=UserTurnStrategies(
                start=[VADUserTurnStartStrategy(enable_interruptions=False)],
                stop=[SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=0.75)],
            ),
        ),
    )

    pipeline = Pipeline(
        [
            transport.input(),
            echo_gate,
            stt,
            user_aggregator,
            llm,
            guard,
            thinking_filler,
            tts,
            transport.output(),
            assistant_aggregator,
        ]
    )

    observer = TranscriptObserver(session, direct_ws=direct_ws_events)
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

    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)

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
        opening = (session.opening_line or "").replace(
            "{user_name}", customer.name or "there"
        ).strip()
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
        session.call_status = "ended"
        session_store.save_session(session)
        await broadcast_session_event(
            session.session_id, {"type": "call_status", "status": "ended"}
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
        "default_opening_line": (
            "Namaste, main Rahul bol raha hoon. Kya abhi aapke paas ek minute hai baat karne ke liye?"
        ),
        "default_instructions": _default_instructions(),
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
    for field_name, value in req.model_dump(exclude_unset=True).items():
        setattr(session, field_name, value)
    return session_store.save_session(session).model_dump()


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
    settings = CalleySettings()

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
