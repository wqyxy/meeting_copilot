from __future__ import annotations

import argparse
import audioop
import html
import json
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
from enum import Enum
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
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QProgressBar,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QStatusBar,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)
from copilot import (
    SYSTEM_PROMPT as COPILOT_SYSTEM_PROMPT,
    CopilotDisplay,
    CopilotResult,
    MeetingContext,
    build_user_message,
    parse_copilot_response,
)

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
    transcript = Signal(int, str, str, str)  # session, source, timestamp, text
    transcript_rebuild = Signal(str)
    copilot = Signal(int, object, int)
    copilot_error = Signal(int)
    audio_level = Signal(str, int)
    fatal = Signal(str)


class MeetingState(Enum):
    IDLE = "未开始"
    RUNNING = "运行中"
    PAUSED = "已暂停"
    STOPPED = "已停止"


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

    def reset(self) -> None:
        self.active = False
        self.frames.clear()
        self.silence_seconds = 0.0
        self.speech_seconds = 0.0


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
        pause_event: threading.Event,
        threshold: int,
        recording_path: Path,
    ):
        super().__init__(name="dual-audio", daemon=True)
        self.bus = bus
        self.asr_queue = asr_queue
        self.stop_event = stop_event
        self.pause_event = pause_event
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
                        if self.stop_event.is_set():
                            break
                        if self.pause_event.is_set():
                            # Keep draining audio devices while paused so resume does not
                            # inherit stale audio. Reset also prevents speech spanning the gap.
                            chunker.reset()
                            self.bus.audio_level.emit(source, 0)
                            continue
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
    def __init__(
        self,
        config: Config,
        bus: Bus,
        work: queue.Queue,
        stop_event: threading.Event,
        pause_event: threading.Event,
        session_id: int,
    ):
        super().__init__(name="transcriber", daemon=True)
        self.config = config
        self.bus = bus
        self.work = work
        self.stop_event = stop_event
        self.pause_event = pause_event
        self.session_id = session_id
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
            if self.pause_event.is_set():
                time.sleep(0.1)
                continue
            try:
                source, captured_at, audio = self.work.get(timeout=0.2)
            except queue.Empty:
                continue
            if self.pause_event.is_set():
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
                if text and not self.pause_event.is_set() and not self.stop_event.is_set():
                    self.bus.transcript.emit(
                        self.session_id, source, captured_at.strftime("%H:%M:%S"), text
                    )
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

    def copilot(self, context: MeetingContext, previous_signature: str, new_transcript: str) -> CopilotResult:
        response = self._client().chat.completions.create(
            model=self.config.model,
            reasoning_effort=self.config.reasoning_effort,
            messages=[
                {"role": "system", "content": COPILOT_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": build_user_message(context, previous_signature, new_transcript),
                },
            ],
            temperature=0.25,
        )
        return parse_copilot_response(
            (response.choices[0].message.content or "").strip(),
            simplify=SIMPLIFIER.convert,
        )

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
        self.pause_event = threading.Event()
        self.meeting_state = MeetingState.IDLE
        self.meeting_session_id = 0
        self.asr_queue: queue.Queue = queue.Queue(maxsize=20)
        self.entries: list[dict] = []
        self.last_analyzed_count = 0
        self.copilot_context = MeetingContext()
        self.previous_display_signature = ""
        self.previous_action = ""
        self.previous_action_time = ""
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
        self.transcript_autosave_timer = QTimer(self)
        self.transcript_autosave_timer.timeout.connect(self.save_transcript)
        self._set_meeting_state(MeetingState.IDLE)

    def _build_ui(self):
        self.setWindowTitle("AI Meeting Copilot — 腾讯会议")
        self.resize(1360, 820)
        self.setMinimumSize(980, 640)

        root = QWidget()
        root.setObjectName("appRoot")
        layout = QVBoxLayout(root)
        layout.setContentsMargins(24, 20, 24, 16)
        layout.setSpacing(16)

        toolbar = QFrame()
        toolbar.setObjectName("toolbar")
        toolbar_layout = QHBoxLayout(toolbar)
        toolbar_layout.setContentsMargins(18, 14, 18, 14)
        toolbar_layout.setSpacing(10)

        brand = QVBoxLayout()
        brand.setSpacing(1)
        title = QLabel("会议副驾")
        title.setObjectName("appTitle")
        subtitle = QLabel("实时转写 · 智能提示")
        subtitle.setObjectName("appSubtitle")
        brand.addWidget(title)
        brand.addWidget(subtitle)
        toolbar_layout.addLayout(brand)

        self.meeting_status = QLabel()
        self.meeting_status.setObjectName("meetingStatus")
        toolbar_layout.addWidget(self.meeting_status)
        toolbar_layout.addSpacing(14)

        self.start_button = QPushButton("开始会议")
        self.start_button.setObjectName("primaryButton")
        self.pause_button = QPushButton("暂停")
        self.pause_button.setObjectName("secondaryButton")
        self.stop_button = QPushButton("结束")
        self.stop_button.setObjectName("dangerButton")
        for button in (self.start_button, self.pause_button, self.stop_button):
            button.setFixedHeight(36)
        toolbar_layout.addWidget(self.start_button)
        toolbar_layout.addWidget(self.pause_button)
        toolbar_layout.addWidget(self.stop_button)

        toolbar_layout.addStretch(1)
        self.refresh_button = QPushButton("刷新 AI")
        self.refresh_button.setObjectName("secondaryButton")
        self.refresh_button.setFixedHeight(36)
        toolbar_layout.addWidget(self.refresh_button)

        refresh_settings = QHBoxLayout()
        refresh_settings.setSpacing(6)
        self.ai_interval_label = QLabel("刷新")
        self.ai_interval_label.setObjectName("mutedLabel")
        self.ai_interval_spin = QSpinBox()
        self.ai_interval_spin.setRange(1, 3600)
        self.ai_interval_spin.setValue(self.config.ai_interval)
        self.ai_interval_spin.setSuffix(" 秒")
        self.ai_interval_spin.setFixedHeight(32)
        refresh_settings.addWidget(self.ai_interval_label)
        refresh_settings.addWidget(self.ai_interval_spin)
        toolbar_layout.addLayout(refresh_settings)

        self.topmost = QCheckBox("置顶")
        toolbar_layout.addWidget(self.topmost)
        toolbar_layout.addSpacing(6)

        self.mic_level = self._build_level_meter("Me", "me")
        self.other_level = self._build_level_meter("Other", "other")
        toolbar_layout.addWidget(self.mic_level)
        toolbar_layout.addWidget(self.other_level)

        splitter = QSplitter(Qt.Horizontal)
        splitter.setObjectName("contentSplitter")
        splitter.setHandleWidth(10)

        left = self._build_panel("实时转写", "正在监听系统声音（Other）与麦克风（Me）")
        left_layout = left.layout()
        self.transcript_box = QTextBrowser()
        self.transcript_box.setObjectName("transcriptBox")
        self.transcript_box.setOpenExternalLinks(False)
        self.transcript_box.setFont(QFont("Microsoft YaHei UI", 11))
        left_layout.addWidget(self.transcript_box)

        right = self._build_panel("AI 副驾", "基于最新对话生成可直接使用的会议提示")
        right_layout = right.layout()
        self.copilot_status = QLabel("等待有效对话")
        self.copilot_status.setObjectName("copilotStatus")
        self.copilot_status.setProperty("state", "waiting")
        right_layout.addWidget(self.copilot_status)

        self.copilot_scroll = QScrollArea()
        self.copilot_scroll.setObjectName("copilotScroll")
        self.copilot_scroll.setWidgetResizable(True)
        self.copilot_scroll.setFrameShape(QFrame.NoFrame)
        copilot_content = QWidget()
        copilot_content.setObjectName("copilotContent")
        self.copilot_content_layout = QVBoxLayout(copilot_content)
        self.copilot_content_layout.setContentsMargins(0, 0, 0, 0)
        self.copilot_content_layout.setSpacing(10)
        self.action_card, self.action_title, self.action_body = self._build_copilot_card("现在可以说", "action")
        self.changes_card, self.changes_title, self.changes_body = self._build_copilot_card("刚刚识别", "default")
        self.questions_card, self.questions_title, self.questions_body = self._build_copilot_card("需要确认", "default")
        self.risks_card, self.risks_title, self.risks_body = self._build_copilot_card("风险", "risk")
        for card in (self.action_card, self.changes_card, self.questions_card, self.risks_card):
            self.copilot_content_layout.addWidget(card)
        self.copilot_content_layout.addStretch(1)
        self.copilot_scroll.setWidget(copilot_content)
        right_layout.addWidget(self.copilot_scroll)

        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setSizes([760, 560])
        splitter.setStretchFactor(0, 58)
        splitter.setStretchFactor(1, 42)

        layout.addWidget(toolbar)
        layout.addWidget(splitter, 1)
        self.setCentralWidget(root)

        status_bar = QStatusBar()
        status_bar.setObjectName("statusBar")
        status_bar.setSizeGripEnabled(False)
        self.setStatusBar(status_bar)
        self._apply_theme()
        self.rebuild_transcript()
        self._render_copilot_waiting()

    @staticmethod
    def _build_panel(title_text: str, subtitle_text: str) -> QFrame:
        panel = QFrame()
        panel.setObjectName("panel")
        panel_layout = QVBoxLayout(panel)
        panel_layout.setContentsMargins(18, 16, 18, 18)
        panel_layout.setSpacing(12)
        header = QVBoxLayout()
        header.setSpacing(2)
        title = QLabel(title_text)
        title.setObjectName("panelTitle")
        subtitle = QLabel(subtitle_text)
        subtitle.setObjectName("panelSubtitle")
        subtitle.setWordWrap(True)
        header.addWidget(title)
        header.addWidget(subtitle)
        panel_layout.addLayout(header)
        return panel

    @staticmethod
    def _build_copilot_card(title_text: str, tone: str) -> tuple[QFrame, QLabel, QLabel]:
        card = QFrame()
        card.setObjectName("copilotCard")
        card.setProperty("tone", tone)
        layout = QVBoxLayout(card)
        layout.setContentsMargins(14, 12, 14, 13)
        layout.setSpacing(6)
        title = QLabel(title_text)
        title.setObjectName("copilotCardTitle")
        body = QLabel()
        body.setObjectName("copilotCardBody")
        body.setWordWrap(True)
        body.setTextFormat(Qt.RichText)
        body.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(title)
        layout.addWidget(body)
        return card, title, body

    @staticmethod
    def _build_level_meter(name: str, tone: str) -> QWidget:
        meter = QWidget()
        meter.setObjectName("levelMeter")
        meter.setProperty("tone", tone)
        meter_layout = QVBoxLayout(meter)
        meter_layout.setContentsMargins(0, 0, 0, 0)
        meter_layout.setSpacing(3)
        label = QLabel(name)
        label.setObjectName("meterLabel")
        bar = QProgressBar()
        bar.setObjectName("levelBar")
        bar.setProperty("tone", tone)
        bar.setRange(0, 100)
        bar.setValue(0)
        bar.setTextVisible(False)
        bar.setFixedSize(72, 5)
        meter_layout.addWidget(label)
        meter_layout.addWidget(bar)
        meter.level_bar = bar
        return meter

    def _apply_theme(self):
        self.setStyleSheet("""
            QMainWindow, QWidget#appRoot { background: #111318; color: #ecf0f8; }
            QFrame#toolbar, QFrame#panel { background: #1a1e27; border: 1px solid #292f3c; border-radius: 12px; }
            QLabel#appTitle { color: #f7f8fc; font-size: 19px; font-weight: 700; }
            QLabel#appSubtitle, QLabel#panelSubtitle, QLabel#mutedLabel, QLabel#meterLabel { color: #8993a7; font-size: 11px; }
            QLabel#panelTitle { color: #f1f4fa; font-size: 16px; font-weight: 700; }
            QLabel#meetingStatus { border-radius: 10px; padding: 7px 10px; font-size: 12px; font-weight: 700; }
            QLabel#meetingStatus[state="idle"], QLabel#meetingStatus[state="stopped"] { background: #252b37; color: #aeb8cb; }
            QLabel#meetingStatus[state="running"] { background: #163d38; color: #6ee7c0; }
            QLabel#meetingStatus[state="paused"] { background: #49391e; color: #f6ca72; }
            QPushButton { border: 1px solid #333b4a; border-radius: 8px; padding: 0 13px; color: #e8edf7; background: #252b37; font-weight: 600; }
            QPushButton:hover { background: #30394a; border-color: #49556b; }
            QPushButton:pressed { background: #1c2230; }
            QPushButton:disabled { background: #1b202a; color: #657086; border-color: #292f3c; }
            QPushButton#primaryButton { background: #6675e8; border-color: #7887f6; color: white; }
            QPushButton#primaryButton:hover { background: #7483f4; }
            QPushButton#dangerButton { background: #3c2730; border-color: #69404e; color: #ffb2c0; }
            QPushButton#dangerButton:hover { background: #55313e; }
            QCheckBox { color: #b7c0d1; spacing: 6px; }
            QCheckBox::indicator { width: 15px; height: 15px; border-radius: 4px; border: 1px solid #4c586d; background: #151922; }
            QCheckBox::indicator:checked { background: #6675e8; border-color: #7887f6; }
            QSpinBox { min-width: 68px; padding: 0 7px; border: 1px solid #333b4a; border-radius: 7px; background: #151922; color: #dce3f0; }
            QSpinBox::up-button, QSpinBox::down-button { width: 15px; border: none; background: #252b37; }
            QTextBrowser#transcriptBox { background: #151922; border: 1px solid #292f3c; border-radius: 9px; padding: 4px; selection-background-color: #5363c4; }
            QScrollArea#copilotScroll { background: transparent; border: 0; }
            QWidget#copilotContent { background: transparent; }
            QLabel#copilotStatus { background: #252b37; color: #aeb8cb; border-radius: 7px; padding: 6px 9px; font-size: 11px; font-weight: 600; }
            QLabel#copilotStatus[state="analyzing"] { background: #26334f; color: #aab9ff; }
            QLabel#copilotStatus[state="updated"] { background: #163d38; color: #6ee7c0; }
            QLabel#copilotStatus[state="none"] { background: #252b37; color: #aeb8cb; }
            QLabel#copilotStatus[state="error"] { background: #493027; color: #ffba9d; }
            QFrame#copilotCard { background: #151922; border: 1px solid #303847; border-radius: 10px; }
            QFrame#copilotCard[tone="action"] { background: #202648; border-color: #5969db; }
            QFrame#copilotCard[tone="previous"] { background: #1a1e27; border-color: #394253; }
            QFrame#copilotCard[tone="risk"] { background: #302126; border-color: #754551; }
            QLabel#copilotCardTitle { color: #aeb8ff; font-size: 12px; font-weight: 700; }
            QFrame#copilotCard[tone="risk"] QLabel#copilotCardTitle { color: #ffb5c1; }
            QLabel#copilotCardBody { color: #e7ebf4; font-size: 14px; line-height: 1.55; }
            QScrollBar:vertical { background: transparent; width: 10px; margin: 6px 2px; }
            QScrollBar::handle:vertical { background: #3a4354; min-height: 28px; border-radius: 4px; }
            QScrollBar::handle:vertical:hover { background: #536078; }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
            QSplitter::handle { background: transparent; }
            QSplitter::handle:hover { background: #46536d; }
            QWidget#levelMeter { min-width: 72px; }
            QProgressBar#levelBar { border: 0; background: #2a303c; border-radius: 2px; }
            QProgressBar#levelBar::chunk { border-radius: 2px; background: #7a8af8; }
            QProgressBar#levelBar[tone="other"]::chunk { background: #59c7b0; }
            QStatusBar#statusBar { background: #111318; color: #7f899c; font-size: 11px; padding: 3px 10px; }
        """)

    def _set_copilot_status(self, text: str, state: str):
        self.copilot_status.setText(text)
        self.copilot_status.setProperty("state", state)
        self.copilot_status.style().unpolish(self.copilot_status)
        self.copilot_status.style().polish(self.copilot_status)

    @staticmethod
    def _evidence_html(items) -> str:
        rows = []
        for item in items:
            evidence = f" <span style='color:#8993a7'>· {'、'.join(item.evidence_times)}</span>" if item.evidence_times else ""
            rows.append(f"• {html.escape(item.text)}{evidence}")
        return "<br>".join(rows)

    @staticmethod
    def _questions_html(items: list[str]) -> str:
        return "<br>".join(f"• {html.escape(item)}" for item in items)

    @staticmethod
    def _set_card(card: QFrame, title: QLabel, body: QLabel, title_text: str, body_html: str, tone: str = "default"):
        card.setVisible(bool(body_html))
        if not body_html:
            return
        title.setText(title_text)
        body.setText(body_html)
        card.setProperty("tone", tone)
        card.style().unpolish(card)
        card.style().polish(card)

    def _render_copilot_waiting(self):
        self._set_copilot_status("等待有效对话", "waiting")
        self._set_card(self.action_card, self.action_title, self.action_body, "现在可以说", "暂无需要立即回应", "default")
        for card, title, body in (
            (self.changes_card, self.changes_title, self.changes_body),
            (self.questions_card, self.questions_title, self.questions_body),
            (self.risks_card, self.risks_title, self.risks_body),
        ):
            self._set_card(card, title, body, "", "")

    def _render_copilot_result(self, result: CopilotResult, updated_at: str):
        display = result.display
        if display.update_type == "action_required" and display.say_now:
            self.previous_action = display.say_now
            self.previous_action_time = updated_at
            self._set_card(self.action_card, self.action_title, self.action_body, "现在可以说", html.escape(display.say_now), "action")
        elif display.update_type == "none" and self.previous_action:
            self._set_card(self.action_card, self.action_title, self.action_body, f"上一条建议 · {self.previous_action_time}", html.escape(self.previous_action), "previous")
        else:
            self._set_card(self.action_card, self.action_title, self.action_body, "现在可以说", "暂不需要立即回应", "default")

        self._set_card(self.changes_card, self.changes_title, self.changes_body, "刚刚识别", self._evidence_html(display.changes))
        self._set_card(self.questions_card, self.questions_title, self.questions_body, "需要确认", self._questions_html(display.questions))
        self._set_card(self.risks_card, self.risks_title, self.risks_body, "风险", self._evidence_html(display.risks), "risk")
        if display.update_type == "none":
            self._set_copilot_status(f"暂无新内容 · {updated_at}", "none")
        else:
            self._set_copilot_status(f"已更新 {updated_at} · {display.headline}", "updated")

    def _connect(self):
        self.bus.status.connect(self.statusBar().showMessage)
        self.bus.transcript.connect(self.add_transcript)
        self.bus.transcript_rebuild.connect(lambda _text: self.rebuild_transcript())
        self.bus.copilot.connect(self.apply_copilot)
        self.bus.copilot_error.connect(self.apply_copilot_error)
        self.bus.audio_level.connect(self.update_level)
        self.bus.fatal.connect(self.show_error)
        self.start_button.clicked.connect(self.start_meeting)
        self.pause_button.clicked.connect(self.pause_meeting)
        self.stop_button.clicked.connect(self.stop_meeting)
        self.refresh_button.clicked.connect(self.refresh_ai)
        self.ai_interval_spin.valueChanged.connect(self.set_ai_interval)
        self.topmost.toggled.connect(self.set_topmost)

    def set_ai_interval(self, seconds: int):
        self.config.ai_interval = seconds
        if self.meeting_state == MeetingState.RUNNING:
            self.ai_timer.start(seconds * 1000)
        self.statusBar().showMessage(f"AI 刷新间隔已设为 {seconds} 秒")

    def refresh_ai(self):
        if self.meeting_state != MeetingState.RUNNING:
            self.statusBar().showMessage("会议未在运行，无法刷新 AI")
            return
        if not self.entries:
            self.statusBar().showMessage("暂无转写内容，无法刷新 AI")
            return
        self.maybe_update_ai(force=True)

    def set_topmost(self, enabled: bool):
        self.setWindowFlag(Qt.WindowStaysOnTopHint, enabled)
        self.show()

    def update_level(self, source: str, value: int):
        if self.meeting_state != MeetingState.RUNNING:
            value = 0
        meter = self.mic_level if source == "Me" else self.other_level
        meter.level_bar.setValue(max(0, min(100, value)))

    def _set_meeting_state(self, state: MeetingState):
        self.meeting_state = state
        state_names = {
            MeetingState.IDLE: "未开始",
            MeetingState.RUNNING: "会议进行中",
            MeetingState.PAUSED: "已暂停",
            MeetingState.STOPPED: "已结束",
        }
        self.meeting_status.setText(state_names[state])
        self.meeting_status.setProperty("state", state.name.lower())
        self.meeting_status.style().unpolish(self.meeting_status)
        self.meeting_status.style().polish(self.meeting_status)
        self.start_button.setEnabled(state in (MeetingState.IDLE, MeetingState.PAUSED, MeetingState.STOPPED))
        self.start_button.setText("继续会议" if state == MeetingState.PAUSED else "开始会议")
        self.pause_button.setEnabled(state == MeetingState.RUNNING)
        self.stop_button.setEnabled(state in (MeetingState.RUNNING, MeetingState.PAUSED))
        self.refresh_button.setEnabled(state == MeetingState.RUNNING)

    def _clear_pending_audio(self):
        while True:
            try:
                self.asr_queue.get_nowait()
            except queue.Empty:
                return

    def start_meeting(self):
        if self.meeting_state == MeetingState.PAUSED and self.audio_threads:
            self.pause_event.clear()
            self.transcript_autosave_timer.start(self.TRANSCRIPT_AUTOSAVE_INTERVAL_MS)
            self.ai_timer.start(self.config.ai_interval * 1000)
            self._set_meeting_state(MeetingState.RUNNING)
            self.statusBar().showMessage("会议已继续")
            return
        if self.meeting_state == MeetingState.RUNNING or self.audio_threads:
            return
        now = datetime.now()
        self.meeting_session_id += 1
        self.ai_busy = False
        self.pending_ai = False
        self.pending_ai_force = False
        meeting_name = now.strftime("%Y-%m-%d_%H%M%S")
        self.meeting_dir = ROOT / "meetings" / meeting_name
        suffix = 2
        while self.meeting_dir.exists():
            self.meeting_dir = ROOT / "meetings" / f"{meeting_name}_{suffix}"
            suffix += 1
        self.meeting_dir.mkdir(parents=True, exist_ok=True)
        self.entries.clear()
        self.last_analyzed_count = 0
        self.copilot_context = MeetingContext()
        self.previous_display_signature = ""
        self.previous_action = ""
        self.previous_action_time = ""
        self.rebuild_transcript()
        self._render_copilot_waiting()
        self.asr_queue = queue.Queue(maxsize=20)
        self.stop_event.clear()
        self.pause_event.clear()
        self.transcript_autosave_timer.start(self.TRANSCRIPT_AUTOSAVE_INTERVAL_MS)
        self.ai_timer.start(self.config.ai_interval * 1000)
        self.transcriber = Transcriber(
            self.config,
            self.bus,
            self.asr_queue,
            self.stop_event,
            self.pause_event,
            self.meeting_session_id,
        )
        self.transcriber.start()
        self.audio_threads = [
            DualAudioCapture(
                self.bus,
                self.asr_queue,
                self.stop_event,
                self.pause_event,
                self.config.vad_threshold,
                self.meeting_dir / "audio.wav",
            )
        ]
        for thread in self.audio_threads:
            thread.start()
        self._set_meeting_state(MeetingState.RUNNING)
        if not self.ai.configured:
            self._set_copilot_status("AI 暂不可用：请配置 API", "error")
        self.statusBar().showMessage(f"会议已开始：{self.meeting_dir}")

    def pause_meeting(self):
        if self.meeting_state != MeetingState.RUNNING or not self.audio_threads:
            return
        self.pause_event.set()
        self._clear_pending_audio()
        self.transcript_autosave_timer.stop()
        self.ai_timer.stop()
        self.update_level("Me", 0)
        self.update_level("Other", 0)
        self._set_meeting_state(MeetingState.PAUSED)
        self.statusBar().showMessage("会议已暂停")

    def stop_meeting(self):
        if self.meeting_state not in (MeetingState.RUNNING, MeetingState.PAUSED) or not self.audio_threads:
            return
        self.stop_event.set()
        self.transcript_autosave_timer.stop()
        self.ai_timer.stop()
        for thread in self.audio_threads:
            thread.join(timeout=1.5)
        if self.transcriber:
            self.transcriber.join(timeout=1.0)
        self.audio_threads.clear()
        self.transcriber = None
        self._clear_pending_audio()
        self.save_transcript()
        self.update_level("Me", 0)
        self.update_level("Other", 0)
        self._set_meeting_state(MeetingState.STOPPED)
        self.statusBar().showMessage("会议已结束，正在生成 summary.md…")
        if self.ai.configured and self.entries:
            transcript = self.full_transcript()
            meeting_dir = self.meeting_dir
            threading.Thread(target=self._summary_worker, args=(transcript, meeting_dir), daemon=True).start()
        elif self.meeting_dir:
            (self.meeting_dir / "summary.md").write_text(
                "# Meeting Summary\n\nAI API 未配置，未生成自动总结。\n", encoding="utf-8"
            )

    def _summary_worker(self, transcript: str, meeting_dir: Path | None):
        try:
            result = self.ai.summarize(transcript)
        except Exception as exc:
            result = f"# Meeting Summary\n\n生成失败：{exc}\n"
        if meeting_dir:
            (meeting_dir / "summary.md").write_text(result + "\n", encoding="utf-8")
        self.bus.status.emit("会议总结已保存")

    @staticmethod
    def _normalized(text: str) -> str:
        return re.sub(r"[^\w\u4e00-\u9fff]", "", text).lower()

    def add_transcript(self, session_id: int, source: str, timestamp: str, text: str):
        if session_id != self.meeting_session_id or self.meeting_state != MeetingState.RUNNING:
            return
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
        if not self.entries:
            self.transcript_box.setHtml(
                "<div class='empty-state'><div class='empty-title'>等待会议开始</div>"
                "<div class='empty-copy'>开始后将实时显示 Me 与 Other 的对话。</div></div>"
            )
        else:
            rows = []
            for entry in self.entries:
                source = entry["source"]
                tone = "me" if source == "Me" else "other"
                speaker = "我（Me）" if source == "Me" else "对方（Other）"
                rows.append(
                    "<div class='transcript-row {tone}'>"
                    "<div class='timeline-dot'></div>"
                    "<div class='transcript-content'>"
                    "<div class='transcript-meta'><span class='speaker'>{speaker}</span>"
                    "<span class='timestamp'>{time}</span></div>"
                    "<div class='transcript-text'>{text}</div>"
                    "</div></div>".format(
                        tone=tone,
                        speaker=speaker,
                        time=html.escape(entry["time"]),
                        text=html.escape(entry["text"]).replace("\n", "<br>"),
                    )
                )
            self.transcript_box.setHtml("<div class='transcript-list'>" + "".join(rows) + "</div>")
        self.transcript_box.document().setDefaultStyleSheet("""
            body { color: #dce3f0; font-family: 'Microsoft YaHei UI'; font-size: 14px; }
            .empty-state { margin-top: 36%; text-align: center; }
            .empty-title { color: #dce3f0; font-size: 16px; font-weight: 700; margin-bottom: 7px; }
            .empty-copy { color: #788399; font-size: 13px; }
            .transcript-list { margin: 8px 10px 12px 8px; border-left: 1px solid #303847; }
            .transcript-row { position: relative; margin: 0 0 15px 18px; }
            .timeline-dot { position: absolute; left: -23px; top: 7px; width: 9px; height: 9px; border-radius: 5px; background: #7787f7; }
            .other .timeline-dot { background: #58c9b1; }
            .transcript-content { background: #1d2330; border: 1px solid #2a3343; border-radius: 8px; padding: 9px 11px; }
            .other .transcript-content { background: #172827; border-color: #24413e; }
            .transcript-meta { margin-bottom: 4px; }
            .speaker { color: #aab6ff; font-size: 12px; font-weight: 700; }
            .other .speaker { color: #75dfc9; }
            .timestamp { color: #7d879a; font-size: 11px; margin-left: 9px; }
            .transcript-text { color: #e7ebf4; line-height: 1.55; }
        """)
        scrollbar = self.transcript_box.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

    def full_transcript(self) -> str:
        return "\n\n".join(f"[{e['time']}] {e['source']}:\n{e['text']}" for e in self.entries)

    def incremental_transcript(self, start: int, end: int) -> str:
        return "\n".join(
            f"[{entry['time']}] {entry['source']}: {entry['text']}"
            for entry in self.entries[start:end]
        )

    def save_transcript(self):
        if self.meeting_dir:
            (self.meeting_dir / "transcript.md").write_text(self.full_transcript() + "\n", encoding="utf-8")

    def maybe_update_ai(self, force: bool = False):
        if self.meeting_state != MeetingState.RUNNING or not self.ai.configured:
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
        transcript = self.incremental_transcript(self.last_analyzed_count, snapshot_count)
        if not transcript:
            self.ai_busy = False
            self._set_copilot_status("暂无新内容", "none")
            return
        session_id = self.meeting_session_id
        context = self.copilot_context
        previous_signature = self.previous_display_signature
        self._set_copilot_status("正在分析最新对话…", "analyzing")
        threading.Thread(
            target=self._ai_worker,
            args=(session_id, snapshot_count, transcript, context, previous_signature),
            daemon=True,
        ).start()

    def _ai_worker(
        self,
        session_id: int,
        count: int,
        transcript: str,
        context: MeetingContext,
        previous_signature: str,
    ):
        try:
            result = self.ai.copilot(context, previous_signature, transcript)
            if (
                session_id == self.meeting_session_id
                and self.meeting_state == MeetingState.RUNNING
            ):
                if result.display.update_type != "none" and result.display.signature() == previous_signature:
                    result.display.update_type = "none"
                    result.display.say_now = ""
                    result.display.changes = []
                    result.display.questions = []
                    result.display.risks = []
                self.bus.copilot.emit(session_id, result, count)
        except Exception:
            if session_id == self.meeting_session_id:
                if self.meeting_state == MeetingState.RUNNING:
                    self.bus.copilot_error.emit(session_id)
        finally:
            if session_id != self.meeting_session_id:
                return
            self.ai_busy = False
            if self.pending_ai:
                force = self.pending_ai_force
                self.pending_ai = False
                self.pending_ai_force = False
                QTimer.singleShot(0, lambda: self.maybe_update_ai(force=force))

    def apply_copilot(self, session_id: int, result: CopilotResult, count: int):
        if session_id != self.meeting_session_id or self.meeting_state != MeetingState.RUNNING:
            return
        self.copilot_context = result.meeting_state
        if result.display.update_type != "none":
            self.previous_display_signature = result.display.signature()
        self.last_analyzed_count = count
        updated_at = datetime.now().strftime("%H:%M:%S")
        if self.meeting_dir:
            (self.meeting_dir / "copilot.md").write_text(result.to_markdown() + "\n", encoding="utf-8")
            (self.meeting_dir / "copilot.json").write_text(
                json.dumps(result.to_dict(), ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        self._render_copilot_result(result, updated_at)

    def apply_copilot_error(self, session_id: int):
        if session_id != self.meeting_session_id or self.meeting_state != MeetingState.RUNNING:
            return
        self._set_copilot_status("本轮更新失败，稍后自动重试", "error")
        self.statusBar().showMessage("AI 更新失败；转写仍在继续")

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
