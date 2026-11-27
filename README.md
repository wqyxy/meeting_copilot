# Windows AI Meeting Copilot

Windows-only MVP for Tencent Meeting: default speaker WASAPI loopback (`Other`) plus default microphone (`Me`), local faster-whisper Chinese ASR, and an OpenAI-compatible live copilot.

Each meeting also saves `audio.wav` as a 48 kHz stereo recording: the left channel is the microphone (`Me`) and the right channel is system/remote audio (`Other`).

Meeting artifacts also include `transcript.md`, `summary.md`, and the latest copilot result in `copilot.md` and `copilot.json`. Both copilot artifacts record the background version. If analysis for the current background is pending, they show that status with no recommendations.

## Start

1. Double-click `start.bat`.
2. 打开「详情」→「会议设置」→「AI 模型」，填写服务地址、API 密钥和模型 ID，然后点击「保存」。
3. 点击“开始”，再正常打开腾讯会议。需要临时停止采集时点击“暂停”。在“详情” → “会议设置”点击“结束会议”，保存记录并生成总结。
4. Use headphones where possible.

Run `.venv\Scripts\python.exe main.py --diagnose` to print the selected audio devices without revealing the API key.

## AI 模型配置

实时提示和会后总结共用同一个 OpenAI 兼容 Chat Completions 模型。

- **API 地址**填写服务提供的基础地址，包括所需的路径前缀，例如 `http://localhost:11434/v1`。留空时使用 OpenAI 的官方地址。粘贴带 `/chat/completions` 的完整地址也可以。
- **API 密钥**填写服务提供的密钥。无需认证的自定义服务可以留空。
- **模型 ID**填写服务端提供的完整标识。

点击「测试连接」可用当前填写的配置发送一条简短的模型请求。对话框会显示模型是否返回文本，或提示检查地址、密钥和模型 ID。测试内容只有固定的测试语句，配置仍需点击「保存」才会生效。

保存后立即生效，重启后自动恢复。会中切换时，正在分析的转写会用新配置重新提交。设置保存在应用目录的 `ai-model.json`，其中密钥以明文存储，文件已加入 Git 忽略。

也可在 `.env` 中配置 `AI_BASE_URL`、`AI_API_KEY` 和 `AI_MODEL`，应用内保存的配置优先。仅在服务支持 `reasoning_effort` 时设置 `AI_REASONING_EFFORT`，留空或填 `none` 会省略此参数。

## 小窗与详情抽屉

首次打开为 440 × 320，最小可缩到 360 × 260。应用会记住上次的普通窗口尺寸。会议建议始终留在主视图，小窗出现风险时可点击风险条查看完整内容和时间证据。点击“置顶”可让小窗保持在会议画面上方。

点击“详情”查看转写、提示详情或会议设置。抽屉在小窗和中窗从底部展开，在宽窗从右侧展开。点击“收起详情”或按 `Esc` 即可合上。

转写默认跟随最新对话。向上滚动时会保留阅读位置，点击“回到最新”可恢复跟随。AI 会按设定间隔自动分析，也可在有未分析转写时从会议设置点击“分析新转写”。

## 背景信息

打开“详情” → “会议设置” → “背景信息”，可粘贴项目资料、会议目标或约束，或点击“导入 .md”读取 Markdown 文件（支持 UTF-8、UTF-8 BOM 和 GB18030）。每次导入都会把文件正文追加到编辑区末尾，可继续修改；“清空”只清空编辑区，点击“应用”后才生效，“取消”不改变已应用背景。

背景同时供实时提示和会后总结参考，会与会议转写分开标注，不作为本次会议已确认的事实或决策。背景会发送给已配置的 AI 服务。会中应用新背景后，会基于已有完整转写重新分析；暂停时修改会在恢复后生效，没有转写时等待首段对话。

默认背景保存在应用目录的 `background.md`（已加入 Git 忽略），下次会议和重启后自动复用。可在会前勾选“仅下一场”，或在会中勾选“仅本场”，为一场会议单独设置背景。每场会议的背景都会保存到会议目录的 `background.md`，一次性背景用完后恢复默认设置。清空后点击“应用”可在所选范围内停止使用背景。保存失败时，编辑器会保留草稿供修改或重试。

会中换背景时，副驾归档会标记新版本的分析尚未生成，后续结果会在同一版本下更新。结束时总结使用该时刻的背景快照。

验证：运行 `.venv\Scripts\python.exe -m unittest test_copilot`；设置 `RUN_QT_TESTS=1` 后运行同一命令，可执行 Qt 离屏界面及模拟 AI 测试，无需采集音频或调用真实 AI。
