"""Post-call analysis: summary, output variables and goal for a finished call."""

import json
import re
from typing import Any

from loguru import logger

from calley.config import CalleySettings
from calley.storage import AgentSession

FLAGS = ("callback_requested", "wrong_number", "opted_out", "language_changed", "transferred")


def _transcript_text(session: AgentSession) -> str:
    return "\n".join(
        f"{'Caller' if t.role == 'user' else 'Agent'}: {t.text}"
        for t in session.transcript
        if t.text.strip()
    )


def _prompt(session: AgentSession, transcript: str) -> str:
    variables = "\n".join(
        f'- "{v["name"]}" ({v.get("type", "string")}'
        + (f", one of: {', '.join(v.get('options', []))}" if v.get("type") == "enum" else "")
        + f"): {v.get('description', '')}"
        for v in session.output_variables
        if v.get("name")
    )
    captured = json.dumps(session.captured_details, ensure_ascii=False)[:1500]
    return (
        "You analyse a finished phone call for a CRM. Reply with JSON only, no prose:\n"
        '{"summary": "...", "variables": {...}, "flags": {...}, "open_questions": [...]}\n\n'
        "- summary: plain English, at most 4 short sentences: outcome, what the caller "
        "wanted, what was agreed, next step.\n"
        "- variables: a value for each variable below, taken only from the transcript; "
        "use null when the call didn't settle it. Enum values must be one of the options.\n"
        f"- flags: true or false for each of {', '.join(FLAGS)}.\n"
        "- open_questions: caller questions the agent left unanswered.\n\n"
        f"Variables:\n{variables or '(none)'}\n\n"
        f"Details captured by tools during the call: {captured}\n\n"
        f"Transcript:\n{transcript}"
    )


def _parse(text: str) -> dict[str, Any]:
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    match = re.search(r"\{.*\}", text, re.S)
    return json.loads(match.group(0) if match else text)


def goal_met(session: AgentSession, outputs: dict[str, Any]) -> bool | None:
    """Whether the outputs meet the session's goal rule; None when no rule is set."""
    rule = session.goal_rule or {}
    variable = rule.get("variable")
    if not variable:
        return None
    actual = outputs.get(variable)
    expected = str(rule.get("value", "")).strip().lower()
    if actual is None:
        return False
    return str(actual).strip().lower() == expected


async def _complete(settings: CalleySettings, prompt: str) -> str:
    from openai import AsyncOpenAI

    if settings.openrouter_api_key:
        client = AsyncOpenAI(
            api_key=settings.openrouter_api_key, base_url="https://openrouter.ai/api/v1"
        )
        model = settings.llm_model
    elif settings.openai_api_key:
        client = AsyncOpenAI(api_key=settings.openai_api_key)
        model = settings.openai_model or "gpt-4.1-mini"
    elif settings.google_api_key:
        from google import genai

        resp = genai.Client(api_key=settings.google_api_key).models.generate_content(
            model="gemini-3.5-flash-lite", contents=prompt
        )
        return resp.text or ""
    else:
        return ""
    resp = await client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=700,
        temperature=0,
    )
    return resp.choices[0].message.content or ""


async def analyze_call(settings: CalleySettings, session: AgentSession) -> dict[str, Any]:
    """Analyse the finished call.

    Returns:
        ``{"summary", "outputs", "flags", "open_questions", "goal_achieved"}``, or an
        empty dict when there is no transcript or no LLM is configured.
    """
    transcript = _transcript_text(session)
    if not transcript.strip():
        return {}
    try:
        data = _parse(await _complete(settings, _prompt(session, transcript)))
    except Exception as exc:
        logger.warning(f"Call analysis failed: {exc}")
        return {}
    outputs = data.get("variables") or {}
    for variable in session.output_variables:
        options = variable.get("options") or []
        value = outputs.get(variable.get("name"))
        if variable.get("type") == "enum" and value is not None and value not in options:
            outputs[variable["name"]] = None
    return {
        "summary": str(data.get("summary", "")).strip(),
        "outputs": outputs,
        "flags": {flag: bool((data.get("flags") or {}).get(flag)) for flag in FLAGS},
        "open_questions": list(data.get("open_questions") or []),
        "goal_achieved": goal_met(session, outputs),
    }


async def generate_call_summary(settings: CalleySettings, session: AgentSession) -> str:
    """Return just the summary of the finished call."""
    return (await analyze_call(settings, session)).get("summary", "")
