"""Configuration for the Calley voice worker."""

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class CalleySettings(BaseSettings):
    """Environment-backed settings for the Calley voice worker.

    Defaults follow the Calley Voice Agent stack:
    - STT: Sarvam Saaras/Saarika streaming (``hi-IN``)
    - LLM: Gemini ``gemini-3.5-flash-lite`` via OpenRouter
    - TTS: Sarvam ``bulbul:v4-flash`` (``hi-IN``)
    - Telephony: Exotel primary (8 kHz WebSocket), Twilio backup
    """

    model_config = SettingsConfigDict(
        env_file=(".env", "calley/.env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Sarvam (STT + TTS)
    sarvam_api_key: str = Field(..., alias="SARVAM_API_KEY")
    sarvam_stt_model: str = Field(default="saaras:v4", alias="SARVAM_STT_MODEL")
    sarvam_tts_model: str = Field(default="bulbul:v4-flash", alias="SARVAM_TTS_MODEL")
    sarvam_tts_voice: str = Field(default="shubh_hi_customer", alias="SARVAM_TTS_VOICE")
    sarvam_language: str = Field(default="hi-IN", alias="SARVAM_LANGUAGE")

    # LLM: OpenRouter for "vendor/model" names (default), Gemini for "gemini-*", else OpenAI
    llm_model: str = Field(default="google/gemini-3.5-flash-lite", alias="LLM_MODEL")
    openrouter_api_key: str = Field(default="", alias="OPENROUTER_API_KEY")
    # New calls are refused once this key's OpenRouter spend reaches the budget (USD); 0 disables.
    openrouter_budget_usd: float = Field(default=2.0, alias="OPENROUTER_BUDGET_USD")
    google_api_key: str = Field(default="", alias="GOOGLE_API_KEY")
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    openai_model: str = Field(default="gpt-4.1-mini", alias="OPENAI_MODEL")

    # Telephony (Exotel primary, Twilio backup)
    telephony_provider: str = Field(default="exotel", alias="TELEPHONY_PROVIDER")
    public_ws_url: str = Field(default="", alias="PUBLIC_WS_URL")
    exotel_api_key: str = Field(default="", alias="EXOTEL_API_KEY")
    exotel_api_token: str = Field(default="", alias="EXOTEL_API_TOKEN")
    exotel_sid: str = Field(default="", alias="EXOTEL_SID")
    exotel_caller_id: str = Field(default="", alias="EXOTEL_CALLER_ID")
    exotel_app_id: str = Field(default="", alias="EXOTEL_APP_ID")
    exotel_subdomain: str = Field(default="api.exotel.com", alias="EXOTEL_SUBDOMAIN")
    twilio_account_sid: str = Field(default="", alias="TWILIO_ACCOUNT_SID")
    twilio_auth_token: str = Field(default="", alias="TWILIO_AUTH_TOKEN")
    twilio_from_number: str = Field(default="", alias="TWILIO_FROM_NUMBER")
    # WhatsApp sender for the send_message tool, e.g. "+14155238886" (Twilio sandbox).
    twilio_whatsapp_from: str = Field(default="", alias="TWILIO_WHATSAPP_FROM")

    # State, transcripts, and recordings
    redis_url: str = Field(default="redis://localhost:6379/0", alias="REDIS_URL")
    mongodb_uri: str = Field(default="", alias="MONGODB_URI")
    s3_bucket: str = Field(default="", alias="S3_BUCKET")

    # Calley CRM APIs (tools)
    calley_crm_base_url: str = Field(default="http://localhost:3000", alias="CALLEY_CRM_BASE_URL")
    calley_crm_api_key: str = Field(default="", alias="CALLEY_CRM_API_KEY")

    # Sarvam / External MCP integration
    sarvam_mcp_enabled: bool = Field(default=False, alias="SARVAM_MCP_ENABLED")
    mcp_server_url: str = Field(default="", alias="MCP_SERVER_URL")
    mcp_auth_token: str = Field(default="", alias="MCP_AUTH_TOKEN")
    sarvam_mcp_command: str = Field(default="uvx", alias="SARVAM_MCP_COMMAND")
    sarvam_mcp_args: str = Field(default="sarvam-mcp", alias="SARVAM_MCP_ARGS")
    # Comma-separated MCP tool names the LLM may call; "*" exposes every tool.
    sarvam_mcp_tools: str = Field(
        default="sarvam_tools_translate,sarvam_tools_transliterate,sarvam_tools_identify_language",
        alias="SARVAM_MCP_TOOLS",
    )
