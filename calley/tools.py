"""Layer 3 LLM tools for the Calley voice worker.

Tools call your CRM / telephony APIs on demand:
- ``send_payment_link``: Send a payment link via SMS/WhatsApp.
- ``schedule_callback``: Schedule a follow-up callback.
- ``transfer_to_human``: Request a warm/cold transfer to a human agent.
- ``end_call``: Speak an optional final goodbye and hang up the call.
"""

from loguru import logger

from pipecat.frames.frames import EndFrame, TTSSpeakFrame
from pipecat.services.llm_service import FunctionCallParams


async def send_payment_link(params: FunctionCallParams, lead_id: str, channel: str = "whatsapp"):
    """Send a payment link to the customer.

    Args:
        lead_id: The CRM lead identifier for the current call.
        channel: Delivery channel, either "whatsapp" or "sms".
    """
    logger.info(f"[Tool] send_payment_link lead_id={lead_id} channel={channel}")
    # TODO: Integrate with Calley Node.js CRM endpoint (e.g. POST /api/calls/payment-link).
    await params.result_callback(
        {
            "status": "requested",
            "lead_id": lead_id,
            "channel": channel,
            "note": f"Payment link requested on {channel}; it arrives shortly. Say it will "
            "arrive shortly, not that it was sent.",
        }
    )


async def schedule_callback(params: FunctionCallParams, lead_id: str, preferred_time: str):
    """Schedule a callback for the customer at their requested time.

    Args:
        lead_id: The CRM lead identifier for the current call.
        preferred_time: Requested date/time in natural language or ISO format.
    """
    logger.info(f"[Tool] schedule_callback lead_id={lead_id} preferred_time={preferred_time}")
    # TODO: Integrate with Calley Node.js CRM / BullMQ callback queue.
    await params.result_callback(
        {
            "status": "noted",
            "lead_id": lead_id,
            "preferred_time": preferred_time,
            "note": "Callback noted for this time; the team calls then.",
        }
    )


async def transfer_to_human(params: FunctionCallParams, lead_id: str, reason: str):
    """Transfer the active call to a human agent.

    Args:
        lead_id: The CRM lead identifier for the current call.
        reason: Short summary of why the customer needs a human agent.
    """
    logger.info(f"[Tool] transfer_to_human lead_id={lead_id} reason={reason}")
    # TODO: Trigger Exotel/Twilio call transfer API and end/handoff the bot session.
    await params.result_callback(
        {
            "status": "noted",
            "lead_id": lead_id,
            "reason": reason,
            "note": "A person from the team will call the caller back; there is no live "
            "transfer. Say someone will call them back, not that you are connecting them.",
        }
    )


async def save_customer_details(
    params: FunctionCallParams,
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
    logger.info(f"[Tool] save_customer_details name={name!r} email={email!r} notes={notes!r}")
    await params.result_callback(
        {
            "status": "saved",
            "name": name,
            "email": email,
            "notes": notes,
        }
    )


async def end_call(
    params: FunctionCallParams,
    goodbye_message: str = "",
    reason: str = "completed",
):
    """End and hang up the active phone call once the conversation is finished.

    Call this tool when the user says goodbye, thanks, is busy, or does not want
    to continue so the phone line disconnects automatically.

    Args:
        goodbye_message: Optional short final goodbye line to speak before hanging up.
            Leave empty if you already said goodbye in this turn.
        reason: Short reason for ending the call (e.g. "completed", "user_busy", "opted_out").
    """
    logger.info(f"[Tool] end_call reason={reason}")
    await params.result_callback({"status": "ending_call", "reason": reason})
    if goodbye_message.strip():
        speak = TTSSpeakFrame(text=goodbye_message.strip())
        speak.interruptible = False
        await params.llm.push_frame(speak)
    await params.llm.push_frame(EndFrame())
