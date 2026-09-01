# Windows AI Meeting Copilot

Windows-only MVP for Tencent Meeting: default speaker WASAPI loopback (`Other`) plus default microphone (`Me`), local faster-whisper Chinese ASR, and an OpenAI-compatible live copilot.

Each meeting also saves `audio.wav` as a 48 kHz stereo recording: the left channel is the microphone (`Me`) and the right channel is system/remote audio (`Other`).

## Start

1. Copy `.env.example` to `.env` and fill `AI_BASE_URL`, `AI_API_KEY`, and `AI_MODEL`.
2. Double-click `start.bat`.
3. Use headphones where possible, then open Tencent Meeting normally.

Run `.venv\Scripts\python.exe main.py --diagnose` to print the selected audio devices without revealing the API key.
