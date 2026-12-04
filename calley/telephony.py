"""Outbound telephony dialing helpers for Exotel (primary) and Twilio (backup)."""

from dataclasses import dataclass

import httpx

from calley.config import CalleySettings


@dataclass
class DialResult:
    """Outcome of an outbound dial request."""

    provider: str
    call_sid: str
    status: str


async def dial_exotel(
    settings: CalleySettings, to_number: str, session_id: str
) -> DialResult:
    """Trigger an outbound Exotel call connected to the Voicebot flow."""
    missing = [
        name
        for name, val in (
            ("EXOTEL_API_KEY", settings.exotel_api_key),
            ("EXOTEL_API_TOKEN", settings.exotel_api_token),
            ("EXOTEL_SID", settings.exotel_sid),
            ("EXOTEL_CALLER_ID", settings.exotel_caller_id),
            ("EXOTEL_APP_ID", settings.exotel_app_id),
        )
        if not val
    ]
    if missing:
        raise ValueError(f"Missing Exotel config in .env: {', '.join(missing)}")

    url = (
        f"https://{settings.exotel_api_key}:{settings.exotel_api_token}"
        f"@{settings.exotel_subdomain}/v1/Accounts/{settings.exotel_sid}/Calls/connect.json"
    )
    app_url = f"http://my.exotel.com/{settings.exotel_sid}/exoml/start_voice/{settings.exotel_app_id}"
    payload = {
        "From": to_number,
        "CallerId": settings.exotel_caller_id,
        "Url": app_url,
        "CustomField": session_id,
    }
    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.post(url, data=payload)
        resp.raise_for_status()
        data = resp.json()
    call = data.get("Call", {})
    return DialResult(
        provider="exotel",
        call_sid=str(call.get("Sid", "")),
        status=str(call.get("Status", "initiated")),
    )


async def dial_twilio(
    settings: CalleySettings, to_number: str, session_id: str
) -> DialResult:
    """Trigger an outbound Twilio call streaming 8 kHz audio to /ws/telephony/{session_id}."""
    missing = [
        name
        for name, val in (
            ("TWILIO_ACCOUNT_SID", settings.twilio_account_sid),
            ("TWILIO_AUTH_TOKEN", settings.twilio_auth_token),
            ("TWILIO_FROM_NUMBER", settings.twilio_from_number),
            ("PUBLIC_WS_URL", settings.public_ws_url),
        )
        if not val
    ]
    if missing:
        raise ValueError(f"Missing Twilio config in .env: {', '.join(missing)}")

    ws_base = settings.public_ws_url.rstrip("/")
    twiml = (
        "<Response>"
        "<Connect>"
        f'<Stream url="{ws_base}/ws/telephony/{session_id}" />'
        "</Connect>"
        "</Response>"
    )
    url = (
        f"https://api.twilio.com/2010-04-01/Accounts/"
        f"{settings.twilio_account_sid}/Calls.json"
    )
    async with httpx.AsyncClient(
        auth=(settings.twilio_account_sid, settings.twilio_auth_token), timeout=15.0
    ) as client:
        resp = await client.post(
            url,
            data={"To": to_number, "From": settings.twilio_from_number, "Twiml": twiml},
        )
        resp.raise_for_status()
        data = resp.json()
    return DialResult(
        provider="twilio",
        call_sid=str(data.get("sid", "")),
        status=str(data.get("status", "queued")),
    )


async def dial_outbound(
    settings: CalleySettings, provider: str, to_number: str, session_id: str
) -> DialResult:
    """Dispatch an outbound call via the selected telephony provider."""
    cleaned = "".join(c for c in to_number.strip() if c.isdigit() or c == "+")
    if not cleaned:
        raise ValueError("Phone number is required.")
    if not cleaned.startswith("+") and len(cleaned) == 10:
        cleaned = f"+91{cleaned}"
    if provider == "exotel":
        return await dial_exotel(settings, cleaned, session_id)
    if provider == "twilio":
        return await dial_twilio(settings, cleaned, session_id)
    raise ValueError(f"Unsupported telephony provider: {provider}")
