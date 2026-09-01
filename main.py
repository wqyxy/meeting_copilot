from __future__ import annotations

import argparse
import audioop
import os
import queue
import re
import sys
import threading
import time
import wave
from dataclasses import dataclass
from datetime import datetime, timedelta
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pyaudiowpatch as pyaudio
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env", override=False)
os.environ.setdefault("HF_HOME", str(ROOT / "models" / "huggingface"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

# NVIDIA's pip runtime packages keep their DLLs here.  Add them before
# CTranslate2 loads so CUDA is isolated to this app, not installed system-wide.
_dll_directories = []
_site_packages = Path(sys.executable).resolve().parent.parent / "Lib" / "site-packages"
_cuda_locations = [ROOT / "runtime" / "cuda", ROOT / "runtime" / "cuda" / "bin"] + [
    _site_packages / _relative
    for _relative in ("nvidia/cublas/bin", "nvidia/cudnn/bin", "nvidia/cuda_nvrtc/bin")
]
for _directory in _cuda_locations:
    if _directory.exists():
        os.environ["PATH"] = str(_directory) + os.pathsep + os.environ.get("PATH", "")
        if hasattr(os, "add_dll_directory"):
            _dll_directories.append(os.add_dll_directory(str(_directory)))

from faster_whisper import WhisperModel
from openai import OpenAI
from opencc import OpenCC
from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtGui import QCloseEvent, QFont
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QStatusBar,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

COPILOT_SYSTEM_PROMPT = """你是我的私人实时会议 AI Copilot。

你正在旁听一场中文会议。

“Me”代表我。
“Other”代表对方或其他参会者。

你的任务不是复述会议，而是帮助我判断当前局势，以及下一步应该说什么。

回答必须简短，只提供真正有帮助的新信息，并且必须使用简体中文。

输出：

## 当前重点
最多 3 条。

## 对方意图
分析对方真正关注什么。如果证据不足，不要猜测。

## 建议回答
给出最多 2 个我现在可以直接说出口的回答。每个回答尽量控制在 1～2 句话。必须自然、口语化。不要出现“作为 AI”。不要写长篇文章。

## 建议追问
最多 3 个问题。优先帮助我确认：真正需求、预算、时间、决策人、风险、下一步。

## 风险
只有真的存在风险时才写。

如果当前没有值得更新的信息，返回：NO_UPDATE
"""

SUMMARY_PROMPT = """请根据下面的中文会议记录生成简洁 Markdown 总结，严格使用这些标题：
# Meeting Summary
## 核心内容
## Decisions
## Action Items
## Open Questions
## Risks
## Follow-up
没有信息的栏目写“暂无”。不要编造。
"""

SIMPLIFIER = OpenCC("t2s")


def env_value(*names: str, default: str = "") -> str:
    for name in names:
        value = os.getenv(name, "").strip()
        if value:
            return value
    return default


@dataclass
class Config:
    api_key: str = env_value("AI_API_KEY", "OPENAI_API_KEY", "API_KEY")
    base_url: str = env_value("AI_BASE_URL", "OPENAI_BASE_URL", "API_BASE_URL", "BASE_URL")
    model: str = env_value("AI_MODEL", "OPENAI_MODEL")
    reasoning_effort: str = env_value("AI_REASONING_EFFORT", default="none").lower()
    asr_model: str = env_value("ASR_MODEL", default="large-v3-turbo")
    asr_device: str = env_value("ASR_DEVICE", default="cuda").lower()
    ai_interval: int = int(env_value("AI_UPDATE_SECONDS", default="10"))
    vad_threshold: int = int(env_value("VAD_RMS_THRESHOLD", default="180"))


class Bus(QObject):
    status = Signal(str)
    transcript = Signal(str, str, str)  # source, timestamp, text
    transcript_rebuild = Signal(str)
    copilot = Signal(str)
    audio_level = Signal(str, int)
    fatal = Signal(str)


class SpeechChunker:
    """Low-cost live energy gate; faster-whisper's Silero VAD is also enabled."""

    def __init__(self, source: str, rate: int, channels: int, threshold: int):
        self.source = source
        self.rate = rate
        self.channels = channels
        self.threshold = threshold
        self.active = False
        self.frames: list[bytes] = []
        self.silence_seconds = 0.0
        self.speech_seconds = 0.0

    def push(self, raw: bytes) -> np.ndarray | None:
        if not raw:
            return None
        rms = audioop.rms(raw, 2)
        duration = len(raw) / (2 * self.channels * self.rate)
        voiced = rms >= self.threshold
        if voiced:
            self.active = True
            self.speech_seconds += duration
            self.silence_seconds = 0.0
        elif self.active:
            self.silence_seconds += duration

        if self.active:
            self.frames.append(raw)

        total = sum(len(x) for x in self.frames) / (2 * self.channels * self.rate)
        should_flush = self.active and (
            (self.silence_seconds >= 0.75 and self.speech_seconds >= 0.55) or total >= 5.0
        )
        if not should_flush:
            return None

        joined = b"".join(self.frames)
        self.active = False
        self.frames.clear()
        self.silence_seconds = 0.0
        self.speech_seconds = 0.0
        pcm = np.frombuffer(joined, dtype=np.int16).astype(np.float32)
        if self.channels > 1:
            pcm = pcm.reshape(-1, self.channels).mean(axis=1)
        pcm /= 32768.0
        if self.rate != 16000 and len(pcm):
            output_len = max(1, round(len(pcm) * 16000 / self.rate))
            pcm = np.interp(
                np.linspace(0, len(pcm) - 1, output_len),
                np.arange(len(pcm)),
                pcm,
            ).astype(np.float32)
        return pcm


class AudioSource(threading.Thread):
    def __init__(self, source: str, bus: Bus, asr_queue: queue.Queue, stop_event: threading.Event, threshold: int):
        super().__init__(name=f"audio-{source}", daemon=True)
        self.source = source
        self.bus = bus
        self.asr_queue = asr_queue
        self.stop_event = stop_event
        self.threshold = threshold
        self.stream = None

    def run(self) -> None:
        audio = pyaudio.PyAudio()
        try:
            if self.source == "Other":
                device = audio.get_default_wasapi_loopback()
            else:
                device = audio.get_default_input_device_info()
            rate = int(device["defaultSampleRate"])
            channels = max(1, min(2, int(device["maxInputChannels"])))
            frames = max(256, int(rate * 0.10))
            chunker = SpeechChunker(self.source, rate, channels, self.threshold)
            self.stream = audio.open(
                format=pyaudio.paInt16,
                channels=channels,
                rate=rate,
                input=True,
                input_device_index=int(device["index"]),
                frames_per_buffer=frames,
            )
            self.bus.status.emit(f"{self.source} 音频已连接：{device['name']}")
            while not self.stop_event.is_set():
                try:
                    raw = self.stream.read(frames, exception_on_overflow=False)
                    rms = min(100, int(audioop.rms(raw, 2) / 120))
                    self.bus.audio_level.emit(self.source, rms)
                    chunk = chunker.push(raw)
                    if chunk is not None:
                        self.asr_queue.put((self.source, datetime.now(), chunk))
                except OSError as exc:
                    self.bus.status.emit(f"{self.source} 音频读取异常：{exc}")
                    time.sleep(0.2)
        except Exception as exc:
            self.bus.fatal.emit(f"{self.source} 音频启动失败：{exc}")
        finally:
            if self.stream is not None:
                try:
                    self.stream.stop_stream()
                    self.stream.close()
                except Exception:
                    pass
            audio.terminate()


class StereoWaveRecorder:
    """Stream Me to the left channel and Other to the right channel of a WAV file."""

    SAMPLE_WIDTH = 2

    def __init__(self, path: Path, target_rate: int = 48000):
        self.path = path
        self.target_rate = target_rate
        self.writer = wave.open(str(path), "wb")
        self.writer.setnchannels(2)
        self.writer.setsampwidth(self.SAMPLE_WIDTH)
        self.writer.setframerate(target_rate)
        self.buffers = {"Me": bytearray(), "Other": bytearray()}
        self.rate_states = {"Me": None, "Other": None}
        self.closed = False

    def feed(self, source: str, raw: bytes, rate: int, channels: int) -> None:
        if self.closed or not raw:
            return
        if channels == 1:
            mono = raw
        elif channels == 2:
            mono = audioop.tomono(raw, self.SAMPLE_WIDTH, 0.5, 0.5)
        else:
            raise ValueError(f"不支持录制 {channels} 声道输入")

        if rate != self.target_rate:
            mono, self.rate_states[source] = audioop.ratecv(
                mono,
                self.SAMPLE_WIDTH,
                1,
                rate,
                self.target_rate,
                self.rate_states[source],
            )
        self.buffers[source].extend(mono)
        self._flush_common_frames()

    def _flush_common_frames(self) -> None:
        frame_count = min(len(self.buffers["Me"]), len(self.buffers["Other"])) // self.SAMPLE_WIDTH
        if not frame_count:
            return
        byte_count = frame_count * self.SAMPLE_WIDTH
        left_bytes = bytes(self.buffers["Me"][:byte_count])
        right_bytes = bytes(self.buffers["Other"][:byte_count])
        del self.buffers["Me"][:byte_count]
        del self.buffers["Other"][:byte_count]

        left = np.frombuffer(left_bytes, dtype="<i2")
        right = np.frombuffer(right_bytes, dtype="<i2")
        stereo = np.empty(frame_count * 2, dtype="<i2")
        stereo[0::2] = left
        stereo[1::2] = right
        self.writer.writeframesraw(stereo.tobytes())

    def close(self) -> None:
        if self.closed:
            return
        # A device can finish with a partial block. Preserve it and pad only the
        # shorter source so the two channels always have the same duration.
        longest = max(len(self.buffers["Me"]), len(self.buffers["Other"]))
        for source in ("Me", "Other"):
            missing = longest - len(self.buffers[source])
            if missing:
                self.buffers[source].extend(b"\x00" * missing)
        self._flush_common_frames()
        self.writer.close()
        self.closed = True


class DualAudioCapture(threading.Thread):
    """Own one PortAudio instance; PyAudioWPatch can crash if initialized concurrently."""

    def __init__(
        self,
        bus: Bus,
        asr_queue: queue.Queue,
        stop_event: threading.Event,
        threshold: int,
        recording_path: Path,
    ):
        super().__init__(name="dual-audio", daemon=True)
        self.bus = bus
        self.asr_queue = asr_queue
        self.stop_event = stop_event
        self.threshold = threshold
        self.recording_path = recording_path
        self.streams = []

    def run(self) -> None:
        audio = pyaudio.PyAudio()
        recorder = None
        try:
            devices = {
                "Other": audio.get_default_wasapi_loopback(),
                "Me": audio.get_default_input_device_info(),
            }
            pipelines = []
            recorder = StereoWaveRecorder(self.recording_path)
            for source in ("Other", "Me"):
                device = devices[source]
                rate = int(device["defaultSampleRate"])
                channels = max(1, min(2, int(device["maxInputChannels"])))
                frames = max(256, int(rate * 0.10))
                stream = audio.open(
                    format=pyaudio.paInt16,
                    channels=channels,
                    rate=rate,
                    input=True,
                    input_device_index=int(device["index"]),
                    frames_per_buffer=frames,
                )
                self.streams.append(stream)
                pipelines.append(
                    (source, stream, frames, SpeechChunker(source, rate, channels, self.threshold))
                )
                self.bus.status.emit(f"{source} 音频已连接：{device['name']}")

            while not self.stop_event.is_set():
                for source, stream, frames, chunker in pipelines:
                    try:
                        raw = stream.read(frames, exception_on_overflow=False)
                        recorder.feed(source, raw, chunker.rate, chunker.channels)
                        rms = min(100, int(audioop.rms(raw, 2) / 120))
                        self.bus.audio_level.emit(source, rms)
                        chunk = chunker.push(raw)
                        if chunk is not None:
                            try:
                                self.asr_queue.put_nowait((source, datetime.now(), chunk))
                            except queue.Full:
                                self.bus.status.emit("ASR 队列已满，丢弃最旧延迟音频")
                    except OSError as exc:
                        self.bus.status.emit(f"{source} 音频读取异常：{exc}")
        except Exception as exc:
            self.bus.fatal.emit(f"音频启动失败：{exc}")
        finally:
            for stream in self.streams:
                try:
                    stream.stop_stream()
                    stream.close()
                except Exception:
                    pass
            if recorder is not None:
                try:
                    recorder.close()
                    self.bus.status.emit(
                        f"录音已保存：{self.recording_path.name}（左声道 Me，右声道 Other）"
                    )
                except Exception as exc:
                    self.bus.fatal.emit(f"录音保存失败：{exc}")
            audio.terminate()


class Transcriber(threading.Thread):
    def __init__(self, config: Config, bus: Bus, work: queue.Queue, stop_event: threading.Event):
        super().__init__(name="transcriber", daemon=True)
        self.config = config
        self.bus = bus
        self.work = work
        self.stop_event = stop_event
        self.model = None
        self.actual_device = "CPU"
        self.actual_compute = "int8"

    def _load_model(self):
        if self.config.asr_device != "cuda":
            raise RuntimeError("此版本仅允许 ASR_DEVICE=cuda，已禁止 CPU 转写")
        self.bus.status.emit(f"正在加载 {self.config.asr_model}（CUDA float16）…")
        try:
            model = WhisperModel(self.config.asr_model, device="cuda", compute_type="float16")
            list(model.transcribe(np.zeros(16000, dtype=np.float32), language="zh")[0])
            self.actual_device, self.actual_compute = "CUDA", "float16"
            return model
        except Exception as fp16_error:
            self.bus.status.emit(f"CUDA float16 不可用，尝试 CUDA int8_float16：{fp16_error}")
            model = WhisperModel(self.config.asr_model, device="cuda", compute_type="int8_float16")
            list(model.transcribe(np.zeros(16000, dtype=np.float32), language="zh")[0])
            self.actual_device, self.actual_compute = "CUDA", "int8_float16"
            return model

    def run(self) -> None:
        try:
            self.model = self._load_model()
            self.bus.status.emit(
                f"ASR 就绪：{self.config.asr_model} / {self.actual_device} {self.actual_compute}"
            )
        except Exception as exc:
            self.bus.fatal.emit(f"ASR 模型加载失败：{exc}")
            return

        while not self.stop_event.is_set():
            try:
                source, captured_at, audio = self.work.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                segments, _ = self.model.transcribe(
                    audio,
                    language="zh",
                    beam_size=5,
                    vad_filter=True,
                    vad_parameters={"min_silence_duration_ms": 450},
                    condition_on_previous_text=False,
                )
                text = "".join(segment.text for segment in segments).strip()
                text = SIMPLIFIER.convert(re.sub(r"\s+", "", text))
                if text:
                    self.bus.transcript.emit(source, captured_at.strftime("%H:%M:%S"), text)
            except Exception as exc:
                self.bus.status.emit(f"{source} 转写失败（音频继续）：{exc}")


class AIClient:
    def __init__(self, config: Config):
        self.config = config

    @property
    def configured(self) -> bool:
        return bool(self.config.api_key and self.config.model)

    def _client(self) -> OpenAI:
        kwargs = {"api_key": self.config.api_key, "timeout": 25.0, "max_retries": 2}
        if self.config.base_url:
            kwargs["base_url"] = self.config.base_url.rstrip("/")
        return OpenAI(**kwargs)

    def copilot(self, transcript: str, running_summary: str, previous: str) -> str:
        response = self._client().chat.completions.create(
            model=self.config.model,
            reasoning_effort=self.config.reasoning_effort,
            messages=[
                {"role": "system", "content": COPILOT_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"当前增量会议摘要：\n{running_summary or '暂无'}\n\n上一轮建议：\n{previous or '暂无'}\n\n最近对话：\n{transcript}",
                },
            ],
            temperature=0.25,
        )
        return SIMPLIFIER.convert((response.choices[0].message.content or "").strip())

    def summarize(self, transcript: str) -> str:
        response = self._client().chat.completions.create(
            model=self.config.model,
            reasoning_effort=self.config.reasoning_effort,
            messages=[
                {"role": "system", "content": "你是严谨的中文会议纪要助手。"},
                {"role": "user", "content": SUMMARY_PROMPT + "\n\n" + transcript},
            ],
            temperature=0.2,
        )
        return SIMPLIFIER.convert((response.choices[0].message.content or "").strip())


class MainWindow(QMainWindow):
    TRANSCRIPT_AUTOSAVE_INTERVAL_MS = 5_000

    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        self.bus = Bus()
        self.stop_event = threading.Event()
        self.asr_queue: queue.Queue = queue.Queue(maxsize=20)
        self.entries: list[dict] = []
        self.last_analyzed_count = 0
        self.previous_ai = ""
        self.running_summary = ""
        self.ai_busy = False
        self.pending_ai = False
        self.pending_ai_force = False
        self.meeting_dir: Path | None = None
        self.audio_threads: list[DualAudioCapture] = []
        self.transcriber: Transcriber | None = None
        self.ai = AIClient(config)
        self._build_ui()
        self._connect()

        self.ai_timer = QTimer(self)
        self.ai_timer.timeout.connect(self.maybe_update_ai)
        self.ai_timer.start(self.config.ai_interval * 1000)
        self.transcript_autosave_timer = QTimer(self)
        self.transcript_autosave_timer.timeout.connect(self.save_transcript)
        QTimer.singleShot(300, self.start_meeting)

    def _build_ui(self):
        self.setWindowTitle("AI Meeting Copilot — 腾讯会议")
        self.resize(1200, 760)
        splitter = QSplitter(Qt.Horizontal)
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.addWidget(QLabel("LIVE TRANSCRIPT"))
        self.transcript_box = QTextEdit(readOnly=True)
        self.transcript_box.setFont(QFont("Microsoft YaHei UI", 11))
        self.transcript_box.setPlaceholderText("等待系统声音（Other）和麦克风（Me）…")
        left_layout.addWidget(self.transcript_box)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.addWidget(QLabel("AI COPILOT"))
        self.copilot_box = QTextEdit(readOnly=True)
        self.copilot_box.setFont(QFont("Microsoft YaHei UI", 11))
        self.copilot_box.setMarkdown(
            "## 当前重点\n等待有效对话…\n\n## 对方意图\n\n## 建议回答\n\n## 建议追问\n\n## 风险"
        )
        right_layout.addWidget(self.copilot_box)

        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setSizes([650, 550])

        # Keep the meeting controls deliberately compact: this strip should never
        # consume a second row above the transcript/coplayot panels.
        buttons = QHBoxLayout()
        buttons.setContentsMargins(0, 0, 0, 0)
        buttons.setSpacing(6)
        self.start_button = QPushButton("开始新会议")
        self.stop_button = QPushButton("结束并生成总结")
        self.refresh_button = QPushButton("立即刷新 AI")
        self.ai_interval_spin = QSpinBox()
        self.ai_interval_spin.setRange(1, 3600)
        self.ai_interval_spin.setValue(self.config.ai_interval)
        self.ai_interval_spin.setSuffix(" 秒")
        self.ai_interval_label = QLabel("AI 刷新间隔")
        self.topmost = QCheckBox("窗口置顶")
        self.mic_level = QLabel("Me ░░░░░")
        self.other_level = QLabel("Other ░░░░░")
        for control in (
            self.start_button,
            self.stop_button,
            self.refresh_button,
            self.ai_interval_spin,
            self.topmost,
            self.mic_level,
            self.other_level,
        ):
            control.setFixedHeight(30)
            control.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)
        buttons.addWidget(self.start_button)
        buttons.addWidget(self.stop_button)
        buttons.addWidget(self.refresh_button)
        buttons.addWidget(self.ai_interval_label)
        buttons.addWidget(self.ai_interval_spin)
        buttons.addWidget(self.topmost)
        buttons.addStretch()
        buttons.addWidget(self.mic_level)
        buttons.addWidget(self.other_level)

        root = QWidget()
        layout = QVBoxLayout(root)
        layout.addLayout(buttons)
        layout.addWidget(splitter)
        self.setCentralWidget(root)
        self.setStatusBar(QStatusBar())

    def _connect(self):
        self.bus.status.connect(self.statusBar().showMessage)
        self.bus.transcript.connect(self.add_transcript)
        self.bus.transcript_rebuild.connect(self.transcript_box.setPlainText)
        self.bus.copilot.connect(self.apply_copilot)
        self.bus.audio_level.connect(self.update_level)
        self.bus.fatal.connect(self.show_error)
        self.start_button.clicked.connect(self.start_meeting)
        self.stop_button.clicked.connect(self.stop_meeting)
        self.refresh_button.clicked.connect(self.refresh_ai)
        self.ai_interval_spin.valueChanged.connect(self.set_ai_interval)
        self.topmost.toggled.connect(self.set_topmost)

    def set_ai_interval(self, seconds: int):
        self.config.ai_interval = seconds
        self.ai_timer.start(seconds * 1000)
        self.statusBar().showMessage(f"AI 刷新间隔已设为 {seconds} 秒")

    def refresh_ai(self):
        if not self.entries:
            self.statusBar().showMessage("暂无转写内容，无法刷新 AI")
            return
        self.maybe_update_ai(force=True)

    def set_topmost(self, enabled: bool):
        self.setWindowFlag(Qt.WindowStaysOnTopHint, enabled)
        self.show()

    def update_level(self, source: str, value: int):
        bars = min(5, value // 20)
        label = f"{source} " + "█" * bars + "░" * (5 - bars)
        (self.mic_level if source == "Me" else self.other_level).setText(label)

    def start_meeting(self):
        if self.audio_threads:
            return
        now = datetime.now()
        self.meeting_dir = ROOT / "meetings" / now.strftime("%Y-%m-%d_%H%M")
        self.meeting_dir.mkdir(parents=True, exist_ok=True)
        self.entries.clear()
        self.last_analyzed_count = 0
        self.previous_ai = ""
        self.running_summary = ""
        self.transcript_box.clear()
        self.stop_event.clear()
        self.transcript_autosave_timer.start(self.TRANSCRIPT_AUTOSAVE_INTERVAL_MS)
        self.transcriber = Transcriber(self.config, self.bus, self.asr_queue, self.stop_event)
        self.transcriber.start()
        self.audio_threads = [
            DualAudioCapture(
                self.bus,
                self.asr_queue,
                self.stop_event,
                self.config.vad_threshold,
                self.meeting_dir / "audio.wav",
            )
        ]
        for thread in self.audio_threads:
            thread.start()
        if not self.ai.configured:
            self.copilot_box.setMarkdown("## AI 暂时不可用\n请在 `.env` 配置 `AI_API_KEY` 和 `AI_MODEL`。Transcript 会继续运行。")
        self.statusBar().showMessage(f"会议已开始：{self.meeting_dir}")

    def stop_meeting(self):
        if not self.audio_threads:
            return
        self.stop_event.set()
        self.transcript_autosave_timer.stop()
        for thread in self.audio_threads:
            thread.join(timeout=1.5)
        if self.transcriber:
            self.transcriber.join(timeout=1.0)
        self.audio_threads.clear()
        self.save_transcript()
        self.statusBar().showMessage("会议已结束，正在生成 summary.md…")
        if self.ai.configured and self.entries:
            transcript = self.full_transcript()
            threading.Thread(target=self._summary_worker, args=(transcript,), daemon=True).start()
        elif self.meeting_dir:
            (self.meeting_dir / "summary.md").write_text(
                "# Meeting Summary\n\nAI API 未配置，未生成自动总结。\n", encoding="utf-8"
            )

    def _summary_worker(self, transcript: str):
        try:
            result = self.ai.summarize(transcript)
        except Exception as exc:
            result = f"# Meeting Summary\n\n生成失败：{exc}\n"
        if self.meeting_dir:
            (self.meeting_dir / "summary.md").write_text(result + "\n", encoding="utf-8")
        self.bus.status.emit("会议总结已保存")

    @staticmethod
    def _normalized(text: str) -> str:
        return re.sub(r"[^\w\u4e00-\u9fff]", "", text).lower()

    def add_transcript(self, source: str, timestamp: str, text: str):
        now = datetime.now()
        normalized = self._normalized(text)
        # Natural two-source echo suppression: Other wins over a near-identical Me line.
        matches = []
        for index, entry in enumerate(self.entries[-8:]):
            if now - entry["at"] > timedelta(seconds=8) or entry["source"] == source:
                continue
            score = SequenceMatcher(None, normalized, self._normalized(entry["text"])).ratio()
            if score >= 0.84:
                matches.append(len(self.entries) - min(8, len(self.entries)) + index)
        if matches and source == "Me":
            return
        if matches and source == "Other":
            for index in reversed(matches):
                if self.entries[index]["source"] == "Me":
                    self.entries.pop(index)
        self.entries.append({"source": source, "time": timestamp, "text": text, "at": now})
        self.rebuild_transcript()
        self.save_transcript()

    def rebuild_transcript(self):
        self.transcript_box.setPlainText(self.full_transcript())
        cursor = self.transcript_box.textCursor()
        cursor.movePosition(cursor.MoveOperation.End)
        self.transcript_box.setTextCursor(cursor)

    def full_transcript(self) -> str:
        return "\n\n".join(f"[{e['time']}] {e['source']}:\n{e['text']}" for e in self.entries)

    def recent_transcript(self, minutes: int = 3) -> str:
        cutoff = datetime.now() - timedelta(minutes=minutes)
        return "\n".join(f"[{e['time']}] {e['source']}: {e['text']}" for e in self.entries if e["at"] >= cutoff)

    def save_transcript(self):
        if self.meeting_dir:
            (self.meeting_dir / "transcript.md").write_text(self.full_transcript() + "\n", encoding="utf-8")

    def maybe_update_ai(self, force: bool = False):
        if not self.ai.configured:
            return
        if not force and len(self.entries) == self.last_analyzed_count:
            return
        if self.ai_busy:
            self.pending_ai = True
            self.pending_ai_force = self.pending_ai_force or force
            return
        self.ai_busy = True
        self.pending_ai = False
        self.pending_ai_force = False
        snapshot_count = len(self.entries)
        transcript = self.recent_transcript()
        threading.Thread(
            target=self._ai_worker,
            args=(snapshot_count, transcript, self.running_summary, self.previous_ai),
            daemon=True,
        ).start()

    def _ai_worker(self, count: int, transcript: str, running_summary: str, previous: str):
        try:
            result = self.ai.copilot(transcript, running_summary, previous)
            if result and result.strip().upper() != "NO_UPDATE":
                similarity = SequenceMatcher(None, self._normalized(result), self._normalized(previous)).ratio() if previous else 0
                if similarity < 0.88:
                    self.bus.copilot.emit(result)
            self.last_analyzed_count = count
        except Exception as exc:
            self.last_analyzed_count = count
            self.bus.copilot.emit(f"## AI 暂时不可用\n{type(exc).__name__}: {exc}\n\nTranscript 仍在继续。")
        finally:
            self.ai_busy = False
            if self.pending_ai:
                force = self.pending_ai_force
                self.pending_ai = False
                self.pending_ai_force = False
                QTimer.singleShot(0, lambda: self.maybe_update_ai(force=force))

    def apply_copilot(self, text: str):
        if not text.startswith("## AI 暂时不可用"):
            self.previous_ai = text
            self.running_summary = text[:1200]
        if self.meeting_dir:
            (self.meeting_dir / "copilot.md").write_text(text + "\n", encoding="utf-8")
        self.copilot_box.setMarkdown(text)

    def show_error(self, message: str):
        self.statusBar().showMessage(message)
        QMessageBox.warning(self, "Meeting Copilot", message)

    def closeEvent(self, event: QCloseEvent):
        self.stop_event.set()
        self.transcript_autosave_timer.stop()
        self.save_transcript()
        event.accept()


def diagnostic() -> int:
    print("Meeting Copilot diagnostics")
    print(f"Python: {sys.version.split()[0]}")
    print(f"NVIDIA driver visible: {'yes' if os.system('nvidia-smi >nul 2>nul') == 0 else 'no'}")
    with pyaudio.PyAudio() as audio:
        mic = audio.get_default_input_device_info()
        loopback = audio.get_default_wasapi_loopback()
        print(f"Me microphone: [{mic['index']}] {mic['name']} @ {mic['defaultSampleRate']} Hz")
        print(f"Other WASAPI loopback: [{loopback['index']}] {loopback['name']} @ {loopback['defaultSampleRate']} Hz")
    cfg = Config()
    print(f"API base URL: {'configured' if cfg.base_url else 'default/not configured'}")
    print(f"API key: {'configured' if cfg.api_key else 'not configured'}")
    print(f"AI model: {cfg.model or 'not configured'}")
    print(f"ASR model: {cfg.asr_model}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--diagnose", action="store_true")
    args = parser.parse_args()
    if args.diagnose:
        return diagnostic()
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    window = MainWindow(Config())
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
