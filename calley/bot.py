"""Calley Pipecat voice worker entrypoint.

Run locally for WebRTC browser testing:
    uv run python -m calley.bot -t webrtc
    # or: .venv/bin/python -m calley.bot -t webrtc

Run for Exotel (8 kHz WebSocket media stream, primary):
    .venv/bin/python -m calley.bot -t exotel

Run for Twilio (backup):
    .venv/bin/python -m calley.bot -t twilio
"""

import uuid

from dotenv import load_dotenv
from loguru import logger

from calley.config import CalleySettings
from calley.guard import OutputGuardProcessor
from calley.mcp_tools import load_sarvam_mcp_tools
from calley.prompts import CustomerContext, build_system_instruction
from calley.storage import CallStateStore, CallUsageRecord
from calley.tools import (
    end_call,
    save_customer_details,
    schedule_callback,
    send_payment_link,
    transfer_to_human,
)
from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.frames.frames import LLMRunFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker, ProcessorUnusablePolicy
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.services.google.llm import GoogleLLMService
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.openrouter.llm import OpenRouterLLMService
from pipecat.services.sarvam.stt import SarvamSTTService
from pipecat.services.sarvam.tts import SarvamTTSService
from pipecat.transcriptions.language import Language
from pipecat.transports.base_transport import BaseTransport, TransportParams
from pipecat.transports.websocket.fastapi import FastAPIWebsocketParams
from pipecat.turns.user_stop import TurnAnalyzerUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import UserTurnStrategies
from pipecat.workers.runner import WorkerRunner

load_dotenv(override=True)

# Exotel (primary, 8 kHz), Twilio (backup), and WebRTC (local testing).
transport_params = {
    "exotel": lambda: FastAPIWebsocketParams(
        audio_in_enabled=True,
        audio_out_enabled=True,
    ),
    "twilio": lambda: FastAPIWebsocketParams(
        audio_in_enabled=True,
        audio_out_enabled=True,
    ),
    "webrtc": lambda: TransportParams(
        audio_in_enabled=True,
        audio_out_enabled=True,
    ),
}


def _resolve_language(code: str) -> Language:
    try:
        return Language(code)
    except ValueError:
        return Language.HI_IN


async def run_bot(transport: BaseTransport, runner_args: RunnerArguments):
    """Run a single Calley voice call pipeline."""
    settings = CalleySettings()
    call_id = str(uuid.uuid4())
    customer = CustomerContext()  # TODO: Load lead details from Redis/CRM payload.
    language = _resolve_language(settings.sarvam_language)

    store = CallStateStore(settings.redis_url)
    await store.connect()
    usage = CallUsageRecord(
        call_id=call_id,
        lead_id=customer.lead_id,
        telephony_provider=settings.telephony_provider,
    )

    stt = SarvamSTTService(
        api_key=settings.sarvam_api_key,
        settings=SarvamSTTService.Settings(
            model=settings.sarvam_stt_model,
            language=language,
        ),
    )

    if "/" in settings.llm_model:
        llm = OpenRouterLLMService(
            api_key=settings.openrouter_api_key,
            settings=OpenRouterLLMService.Settings(
                model=settings.llm_model,
                system_instruction=build_system_instruction(customer),
            ),
        )
    elif settings.llm_model.startswith("gemini"):
        llm = GoogleLLMService(
            api_key=settings.google_api_key,
            settings=GoogleLLMService.Settings(
                model=settings.llm_model,
                system_instruction=build_system_instruction(customer),
            ),
        )
    else:
        llm = OpenAILLMService(
            api_key=settings.openai_api_key,
            settings=OpenAILLMService.Settings(
                model=settings.openai_model,
                system_instruction=build_system_instruction(customer),
            ),
        )
    llm.register_direct_function(send_payment_link)
    llm.register_direct_function(schedule_callback)
    llm.register_direct_function(transfer_to_human)
    llm.register_direct_function(save_customer_details)
    llm.register_direct_function(end_call)
    mcp_tools = await load_sarvam_mcp_tools(settings)

    guard = OutputGuardProcessor()

    tts = SarvamTTSService(
        api_key=settings.sarvam_api_key,
        settings=SarvamTTSService.Settings(
            model=settings.sarvam_tts_model,
            voice=settings.sarvam_tts_voice,
            language=language,
        ),
    )

    context = LLMContext(
        tools=[
            send_payment_link,
            schedule_callback,
            transfer_to_human,
            save_customer_details,
            end_call,
            *mcp_tools,
        ]
    )
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            vad_analyzer=SileroVADAnalyzer(),
            user_turn_strategies=UserTurnStrategies(
                stop=[TurnAnalyzerUserTurnStopStrategy(turn_analyzer=LocalSmartTurnAnalyzerV3())]
            ),
        ),
    )

    pipeline = Pipeline(
        [
            transport.input(),
            stt,
            user_aggregator,
            llm,
            guard,
            tts,
            transport.output(),
            assistant_aggregator,
        ]
    )

    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(
            audio_in_sample_rate=8000,
            audio_out_sample_rate=8000,
            enable_metrics=True,
            enable_usage_metrics=True,
        ),
        idle_timeout_secs=runner_args.pipeline_idle_timeout_secs,
        processor_unusable_policy=ProcessorUnusablePolicy.END,
    )

    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)
    await runner.add_workers(worker)

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        logger.info(f"Call connected call_id={call_id}")
        await store.set_live_state(call_id, {"status": "connected", "lead_id": customer.lead_id})
        context.add_message(
            {
                "role": "developer",
                "content": "Greet the customer briefly in Hindi/Hinglish and state the purpose of the call.",
            }
        )
        await worker.queue_frames([LLMRunFrame()])

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        logger.info(f"Call disconnected call_id={call_id}")
        usage.transcript = [
            {"role": str(m.get("role", "")), "content": str(m.get("content", ""))}
            for m in context.messages
        ]
        await store.save_call_record(usage)
        await store.close()
        await runner.cancel()

    await runner.run()


async def bot(runner_args: RunnerArguments):
    """Pipecat runner entry point."""
    transport = await create_transport(runner_args, transport_params)
    await run_bot(transport, runner_args)


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
