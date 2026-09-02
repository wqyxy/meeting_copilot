# Windows AI Meeting Copilot

Windows-only MVP for Tencent Meeting: default speaker WASAPI loopback (`Other`) plus default microphone (`Me`), local faster-whisper Chinese ASR, and an OpenAI-compatible live copilot.

Each meeting also saves `audio.wav` as a 48 kHz stereo recording: the left channel is the microphone (`Me`) and the right channel is system/remote audio (`Other`).

Meeting artifacts also include `transcript.md`, `summary.md`, a human-readable `copilot.md`, and the latest validated copilot state in `copilot.json`.

## Start

1. Copy `.env.example` to `.env` and fill `AI_BASE_URL`, `AI_API_KEY`, and `AI_MODEL`.
2. Double-click `start.bat`.
3. 在应用控制栏点击“开始”，再正常打开腾讯会议；如有需要可用“暂停”临时停止采集，点击“停止”保存并生成总结。
4. Use headphones where possible.

Run `.venv\Scripts\python.exe main.py --diagnose` to print the selected audio devices without revealing the API key.
