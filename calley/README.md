# Calley Voice Worker

Hindi-first AI calling worker built on Pipecat, following `Calley_Voice_Agent_Stack_and_Architecture.pdf`.

## Stack

- **Call framework:** Pipecat with `SileroVADAnalyzer` + `LocalSmartTurnAnalyzerV3`
- **Telephony:** Exotel (8 kHz WebSocket media stream, primary) and Twilio (backup)
- **STT:** Sarvam `saaras:v4` (`hi-IN`)
- **LLM:** OpenAI `gpt-4.1-mini`
- **Guard:** `OutputGuardProcessor` between LLM and TTS
- **TTS:** Sarvam `bulbul:v4-flash` (`hi-IN`)
- **State:** Redis (`REDIS_URL`), with hooks for MongoDB and S3

## Setup

1. Copy `.env.example` to `.env` in the repository root (or export the variables):

   ```bash
   cp calley/.env.example .env
   ```

2. Fill in `SARVAM_API_KEY` and `OPENAI_API_KEY` in `.env`.

## Run locally

- **Calley Voice Agent Studio (Sarvam-style Web UI with live transcription & session restore):**

  ```bash
  .venv/bin/python -m calley.web_server
  ```

  Open `http://localhost:7860` in your browser.

- **Browser WebRTC test:**

  ```bash
  .venv/bin/python -m calley.bot -t webrtc
  ```

- **Exotel WebSocket worker (8 kHz):**

  ```bash
  .venv/bin/python -m calley.bot -t exotel
  ```

- **Twilio WebSocket worker (backup):**

  ```bash
  .venv/bin/python -m calley.bot -t twilio
  ```
