# Calley Voice Worker

Hindi-first AI calling agent built on Pipecat. It takes browser calls, outbound Twilio/Exotel calls, and inbound Twilio calls.

## Stack

| Part | What |
|---|---|
| Call framework | Pipecat, Silero VAD + Smart Turn v3 (end-of-turn model) |
| STT | Sarvam `saaras:v4` (`hi-IN`) |
| LLM | OpenRouter `google/gemini-3.5-flash-lite` (default); any OpenRouter model, Gemini or OpenAI direct also supported |
| TTS | Sarvam `bulbul:v4-flash` |
| Tools | CRM function tools + Sarvam MCP tools (translate, transliterate, identify language) |
| Telephony | Twilio (8 kHz media stream), Exotel |
| State | Redis (optional), sessions as JSON in `calley/data/` |

## Quick start

All commands run from the repository root.

```bash
# 1. Install dependencies (once)
uv sync --group dev --all-extras --no-extra gstreamer --no-extra local
brew install cloudflared uv          # tunnel for Twilio; uvx for Sarvam MCP

# 2. Configure keys (once)
cp calley/env.example calley/.env    # then fill in the keys

# 3. Launch
calley/launch.sh
```

`launch.sh` does everything needed for a working agent:

1. Checks `calley/.env`, the virtualenv, and that port 7860 is free.
2. Starts a cloudflared tunnel and writes its address to `PUBLIC_WS_URL`.
3. Starts the web server on http://localhost:7860.
4. Points the Twilio number in `TWILIO_FROM_NUMBER` at `https://<tunnel>/twilio/incoming`, so calls to it reach the agent.

Ctrl+C stops the server and tunnel. Logs go to `calley/data/logs/`.

For browser calls only, with no tunnel and no Twilio changes: `calley/launch.sh --no-tunnel`.

## Required configuration

| Variable | Needed for |
|---|---|
| `SARVAM_API_KEY` | Always (speech in and out) |
| `OPENROUTER_API_KEY` | When `LLM_MODEL` is `vendor/model`, the default |
| `TWILIO_ACCOUNT_SID`, `TWILIO_AUTH_TOKEN`, `TWILIO_FROM_NUMBER` | Phone calls |
| `PUBLIC_WS_URL` | Phone calls; set automatically by `launch.sh` |

See `calley/env.example` for all options.

## Making calls

- **Browser:** open http://localhost:7860, pick or create a session, click **Test in Browser**.
- **Outbound phone:** in the console, enter a number, choose Twilio, click **Call Number**. A Twilio trial account can only call verified numbers.
- **Inbound phone:** call `TWILIO_FROM_NUMBER`. Each call gets a new session titled "Inbound call +…".

## Running pieces by hand

```bash
export PATH="$PATH:$HOME/.local/bin"                  # uvx, for Sarvam MCP
.venv/bin/python -m calley.web_server                  # console + call server on :7860
cloudflared tunnel --url http://localhost:7860         # public URL for Twilio
```

Without `launch.sh`, set `PUBLIC_WS_URL=wss://<tunnel host>` in `calley/.env` and restart the server. Then set the Twilio number's voice webhook to `https://<tunnel host>/twilio/incoming` (HTTP POST).

The CLI worker (`calley/bot.py`) also runs standalone with the Pipecat dev runner:

```bash
.venv/bin/python -m calley.bot -t webrtc   # or -t twilio / -t exotel
```

## Endpoints

| Path | Purpose |
|---|---|
| `GET /` | Web console |
| `POST /twilio/incoming` | Twilio voice webhook for inbound calls; returns TwiML that streams to the agent |
| `POST /api/sessions/{id}/dial` | Start an outbound call for a session |
| `WS /ws/call/{id}` | Browser audio (16 kHz) |
| `WS /ws/telephony/{id}` | Twilio/Exotel media stream (8 kHz) |
| `WS /ws/events/{id}` | Live transcript events for the console |

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| Agent greets, then goes silent | The LLM call fails. Check `calley/data/logs/server.log` for the error. Gemini returns 403 without billing; use an OpenRouter model. |
| Phone call drops after 2–10 s, Twilio errors 31920/31922 | Twilio can't reach `PUBLIC_WS_URL`. The quick-tunnel address changes on every restart; rerun `launch.sh`. |
| Agent doesn't hear the caller | Check the session language matches what's spoken (Hindi = `hi-IN`). |
| "Sarvam MCP ... failed" warning | `uvx` not on `PATH`; install uv. The agent still runs without MCP tools. |
| Port 7860 in use | `kill $(lsof -ti :7860)` |
