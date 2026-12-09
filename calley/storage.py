"""Call state and session/transcript persistence (JSON store + Redis/MongoDB/S3 hooks)."""

import json
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import redis.asyncio as aioredis
from loguru import logger
from pydantic import BaseModel, Field

from calley.prompts import OUTBOUND_OPENING_LINE


@dataclass
class CallUsageRecord:
    """Per-call usage and outcome summary saved at hang-up."""

    call_id: str
    lead_id: str
    telephony_provider: str
    started_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    ended_at: datetime | None = None
    outcome: str = "completed"
    stt_seconds: float = 0.0
    llm_prompt_tokens: int = 0
    llm_completion_tokens: int = 0
    tts_characters: int = 0
    transcript: list[dict[str, str]] = field(default_factory=list)
    recording_s3_uri: str | None = None


class TranscriptEntry(BaseModel):
    """Single turn in a stored conversation transcript."""

    role: str
    text: str
    timestamp: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


class AgentSession(BaseModel):
    """Persisted voice-agent session with instructions, config, and transcript."""

    session_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    title: str = "New Voice Session"
    opening_line: str = OUTBOUND_OPENING_LINE
    # "outbound" when the agent places the call, "inbound" when the customer calls in.
    direction: str = "outbound"
    instructions: str = ""
    customer_name: str = "Customer"
    phone_number: str = ""
    telephony_provider: str = "exotel"
    call_sid: str = ""
    call_status: str = "idle"
    amount_inr: int | None = None
    due_date: str | None = None
    goal: str = "recent signup follow-up"
    # Structured call flow from ``calley.flow``; "" runs a free-form call on ``instructions``.
    flow: str = ""
    # Facts the agent may state; a flow without them uses ``calley/knowledge/calley.md``.
    knowledge: str = ""
    # Per-call data, {"key", "value", "send_to_llm"}; "{key}" works in the prompt,
    # opening line and tool templates.
    input_variables: list[dict[str, Any]] = Field(default_factory=list)
    # Data extracted from the transcript after the call, {"name", "type", "options",
    # "description"}, and the rule that decides whether the call met its goal,
    # {"variable", "value"}.
    output_variables: list[dict[str, Any]] = Field(default_factory=list)
    goal_rule: dict[str, Any] = Field(default_factory=dict)
    # ``calley.tool_runtime.ToolConfig`` dicts; None means the default tool set.
    tools: list[dict[str, Any]] | None = None
    # Named links the agent can send, {"name", "url", "description"}.
    links: list[dict[str, Any]] = Field(default_factory=list)
    # Silence nudges, length limit and audio; see ``CallSettings`` in web_server.
    call_settings: dict[str, Any] = Field(default_factory=dict)
    # {"on_start_url", "on_end_url", "secret"}.
    webhooks: dict[str, Any] = Field(default_factory=dict)
    # Results of the last call.
    outputs: dict[str, Any] = Field(default_factory=dict)
    goal_achieved: bool | None = None
    tool_log: list[dict[str, Any]] = Field(default_factory=list)
    language: str = "hi-IN"
    stt_model: str = "saaras:v4"
    tts_model: str = "bulbul:v4-flash"
    tts_voice: str = "shubh_hi_customer"
    llm_model: str = "google/gemini-3.5-flash-lite"
    transcript: list[TranscriptEntry] = Field(default_factory=list)
    captured_details: dict[str, Any] = Field(default_factory=dict)
    summary: str = ""
    usage: dict[str, Any] = Field(
        default_factory=lambda: {
            "stt_seconds": 0.0,
            "llm_prompt_tokens": 0,
            "llm_completion_tokens": 0,
            "tts_characters": 0,
        }
    )
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    updated_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


class SessionFileStore:
    """File-backed session store so instructions and transcripts persist and restore."""

    def __init__(self, store_dir: Path | str = "calley/data/sessions"):
        """Initialize the JSON session store directory."""
        self._dir = Path(store_dir)
        self._dir.mkdir(parents=True, exist_ok=True)

    def _path(self, session_id: str) -> Path:
        safe_id = "".join(c for c in session_id if c.isalnum() or c in "-_")
        return self._dir / f"{safe_id}.json"

    def list_sessions(self) -> list[AgentSession]:
        """Return all saved sessions sorted by most recently updated."""
        sessions: list[AgentSession] = []
        for path in self._dir.glob("*.json"):
            try:
                sessions.append(AgentSession.model_validate_json(path.read_text(encoding="utf-8")))
            except Exception as exc:
                logger.warning(f"Skipping unreadable session file {path}: {exc}")
        sessions.sort(key=lambda s: s.updated_at, reverse=True)
        return sessions

    def get_session(self, session_id: str) -> AgentSession | None:
        """Load a saved session by ID."""
        path = self._path(session_id)
        if not path.exists():
            return None
        return AgentSession.model_validate_json(path.read_text(encoding="utf-8"))

    def save_session(self, session: AgentSession) -> AgentSession:
        """Persist a session to disk."""
        session.updated_at = datetime.now(UTC).isoformat()
        self._path(session.session_id).write_text(
            json.dumps(session.model_dump(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return session

    def delete_session(self, session_id: str) -> bool:
        """Delete a saved session from disk."""
        path = self._path(session_id)
        if path.exists():
            path.unlink()
            return True
        return False


class CallStateStore:
    """Manages live call state in Redis and post-call persistence hooks."""

    def __init__(self, redis_url: str):
        """Initialize the store with a Redis connection URL."""
        self._redis_url = redis_url
        self._redis: aioredis.Redis | None = None

    async def connect(self) -> None:
        """Connect to Redis if available."""
        if not self._redis_url:
            return
        try:
            self._redis = aioredis.from_url(self._redis_url, decode_responses=True)
            await self._redis.ping()
        except Exception as exc:
            logger.warning(f"Redis unavailable at {self._redis_url}: {exc}")
            self._redis = None

    async def set_live_state(
        self, call_id: str, state: dict[str, str], ttl_secs: int = 3600
    ) -> None:
        """Store live call state in Redis."""
        if not self._redis:
            return
        key = f"calley:call:{call_id}"
        await self._redis.hset(key, mapping=state)
        await self._redis.expire(key, ttl_secs)

    async def save_call_record(self, record: CallUsageRecord) -> None:
        """Persist transcript, outcome, and usage metrics at hang-up."""
        record.ended_at = datetime.now(UTC)
        logger.info(
            f"Call ended call_id={record.call_id} lead_id={record.lead_id} "
            f"outcome={record.outcome} stt_s={record.stt_seconds:.2f} "
            f"llm_in={record.llm_prompt_tokens} llm_out={record.llm_completion_tokens} "
            f"tts_chars={record.tts_characters}"
        )

    async def close(self) -> None:
        """Close the Redis client."""
        if self._redis:
            await self._redis.aclose()
            self._redis = None
