"""Post-call conversation summarizer for Calley sessions."""

from loguru import logger

from calley.config import CalleySettings
from calley.storage import AgentSession


async def generate_call_summary(settings: CalleySettings, session: AgentSession) -> str:
    """Generate a concise structured summary of a completed call."""
    if not session.transcript:
        return ""

    transcript_text = "\n".join(
        f"{'Caller' if t.role == 'user' else 'Agent'}: {t.text}"
        for t in session.transcript
        if t.text.strip()
    )
    if not transcript_text.strip():
        return ""

    details_str = ", ".join(f"{k}: {v}" for k, v in session.captured_details.items() if v)
    prompt = (
        "Summarize this phone call concisely in plain English for a CRM log.\n"
        "Include:\n"
        "1. Outcome (e.g. Callback scheduled, Inquiry captured, User busy, Opted out, Completed)\n"
        "2. Captured details (Name, Email, Callback time, Requirement — or 'None')\n"
        "3. Key takeaway (1-2 short sentences)\n\n"
        f"Known captured fields: {details_str or 'None'}\n\n"
        f"Transcript:\n{transcript_text}"
    )

    try:
        if settings.google_api_key:
            from google import genai

            client = genai.Client(api_key=settings.google_api_key)
            resp = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=prompt,
            )
            return (resp.text or "").strip()

        if settings.openai_api_key:
            from openai import AsyncOpenAI

            client = AsyncOpenAI(api_key=settings.openai_api_key)
            resp = await client.chat.completions.create(
                model=settings.openai_model or "gpt-4.1-mini",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=220,
            )
            return (resp.choices[0].message.content or "").strip()
    except Exception as exc:
        logger.warning(f"Failed to generate call summary: {exc}")

    return ""
