import json
import os
import shutil
import threading
import time
import unittest
import uuid
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from copilot import CopilotParseError, MeetingContext, build_user_message, parse_copilot_response


class CopilotProtocolTests(unittest.TestCase):
    def test_parses_fenced_json_and_normalizes_text(self):
        raw = """```json
        {"meeting_state":{"confirmed_facts":[{"text":"預算為十萬","evidence_times":["15:19:29"]}],"decisions":[],"constraints":[],"open_questions":[],"risks":[],"uncertainties":[]},"display":{"update_type":"action_required","headline":"確認範圍","say_now":"先確認首期範圍。再確認時間。第三句不應保留。","changes":[{"text":"預算已提出","evidence_times":["15:19:29"]}],"questions":["十月底是硬節點嗎？"],"risks":[],"confidence":"high"}}
        ```"""
        result = parse_copilot_response(raw, simplify=lambda value: value.replace("預算", "预算").replace("範圍", "范围"))
        self.assertEqual(result.meeting_state.confirmed_facts[0].text, "预算為十萬")
        self.assertEqual(result.display.update_type, "action_required")
        self.assertEqual(result.display.say_now, "先確認首期范围。再確認時間。")
        self.assertEqual(result.display.changes[0].evidence_times, ["15:19:29"])

    def test_rejects_missing_or_invalid_top_level_contract(self):
        with self.assertRaises(CopilotParseError):
            parse_copilot_response("not json")
        with self.assertRaises(CopilotParseError):
            parse_copilot_response(json.dumps({"meeting_state": {}, "display": {"update_type": "later"}}))

    def test_limits_items_and_requires_evidence_for_confirmed_facts(self):
        payload = {
            "meeting_state": {
                "confirmed_facts": [
                    {"text": "无证据的事实", "evidence_times": []},
                    {"text": "有证据的事实", "evidence_times": ["09:00:00", "bad"]},
                ],
                "decisions": [{"text": str(index), "evidence_times": []} for index in range(6)],
                "constraints": [], "open_questions": [], "risks": [], "uncertainties": [],
            },
            "display": {"update_type": "none", "headline": "无更新", "say_now": "不会显示", "changes": [], "questions": [], "risks": [], "confidence": "invalid"},
        }
        result = parse_copilot_response(json.dumps(payload, ensure_ascii=False))
        self.assertEqual([item.text for item in result.meeting_state.confirmed_facts], ["有证据的事实"])
        self.assertEqual(len(result.meeting_state.decisions), 4)
        self.assertEqual(result.display.confidence, "medium")
        self.assertEqual(result.display.say_now, "")

    def test_context_message_keeps_state_separate_from_new_transcript(self):
        context = MeetingContext()
        message = build_user_message(context, "previous-display-only", "[15:19:29] Other: 预算十万")
        self.assertIn("previous-display-only", message)
        self.assertIn("[15:19:29] Other: 预算十万", message)
        self.assertIn('"confirmed_facts": []', message)

    def test_background_is_separate_and_optional(self):
        message = build_user_message(MeetingContext(), "", "[09:00:00] Other: 待确认", "# 项目背景\n预算十万")
        self.assertIn(json.dumps("# 项目背景\n预算十万", ensure_ascii=False), message)
        self.assertIn("不是本次会议事实", message)
        transcript_section = message.split("本轮新增转写", 1)[1]
        self.assertNotIn("预算十万", transcript_section)
        self.assertIn("待确认", transcript_section)
        self.assertIn('""', build_user_message(MeetingContext(), "", "转写"))


@unittest.skipUnless(os.environ.get("RUN_QT_TESTS") == "1", "set RUN_QT_TESTS=1 to run Qt offscreen tests")
class CopilotUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from PySide6.QtGui import QFont, QFontDatabase
        from main import Config, MainWindow
        cls.app = QApplication.instance() or QApplication([])
        cls.app.setStyle("Fusion")
        # Restricted Windows runners may not discover installed fonts.
        font_path = Path("C:/Windows/Fonts/msyh.ttc")
        if font_path.exists():
            font_id = QFontDatabase.addApplicationFont(str(font_path))
            if font_id >= 0:
                cls.app.setFont(QFont(QFontDatabase.applicationFontFamilies(font_id)[0], 9))
        cls.Config = Config
        cls.MainWindow = MainWindow

    def setUp(self):
        # Inherit the workspace ACL; tempfile's private Windows ACL excludes
        # restricted test runners even when its parent is writable.
        self.test_directory = Path(__file__).resolve().parent / "__pycache__"
        self.root = self.test_directory / ("background-tests-" + uuid.uuid4().hex)
        self.root.mkdir()
        self.addCleanup(self.cleanup_files)
        root_patch = patch("main.ROOT", self.root)
        root_patch.start()
        self.addCleanup(root_patch.stop)

    def cleanup_files(self):
        self.root.resolve().relative_to(self.test_directory.resolve())
        shutil.rmtree(self.root)

    def window(self, configured=False):
        from PySide6.QtCore import QSettings

        settings = QSettings(str(self.root / "window.ini"), QSettings.IniFormat)
        window = self.MainWindow(
            self.Config(api_key="test" if configured else "", base_url="", model="test" if configured else "", ai_interval=3600),
            settings=settings,
        )
        self.addCleanup(self.close_window, window)
        return window

    @staticmethod
    def close_window(window):
        from PySide6.QtCore import QCoreApplication, QEvent

        window.close()
        window.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)

    def result(self, headline="新建议"):
        from copilot import CopilotDisplay, CopilotResult
        return CopilotResult(MeetingContext(), CopilotDisplay(update_type="action_required", headline=headline, say_now=headline + "。"))

    def running_window(self):
        from main import MeetingState
        window = self.window(configured=True)
        window.meeting_session_id = 1
        window._set_meeting_state(MeetingState.RUNNING)
        window.meeting_dir = self.root / ("meeting-" + uuid.uuid4().hex)
        window.meeting_dir.mkdir()
        window.entries = [{"source": "Other", "time": "09:00:00", "text": "先确认目标", "at": datetime.now()}]
        return window

    def wait_until(self, condition):
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            self.app.processEvents()
            if condition():
                return
            time.sleep(0.005)
        self.fail("Qt/worker did not complete within 3 seconds")

    def edit_background(self, window, interact):
        from main import BackgroundDialog
        from PySide6.QtCore import QTimer

        failures = []

        def create_dialog(*args, **kwargs):
            dialog = BackgroundDialog(*args, **kwargs)

            def drive_dialog():
                try:
                    interact(dialog)
                except Exception as exc:
                    failures.append(exc)
                finally:
                    if dialog.isVisible():
                        dialog.reject()

            QTimer.singleShot(0, drive_dialog)
            return dialog

        with patch("main.BackgroundDialog", side_effect=create_dialog):
            window.background_button.click()
        if failures:
            raise failures[0]

    def test_no_update_downgrades_previous_action(self):
        from copilot import CopilotDisplay, CopilotResult, MeetingContext
        window = self.window()
        action = CopilotResult(MeetingContext(), CopilotDisplay(update_type="action_required", headline="回应", say_now="先确认范围。"))
        window._render_copilot_result(action, "10:00:00")
        none = CopilotResult(MeetingContext(), CopilotDisplay(update_type="none"))
        window._render_copilot_result(none, "10:00:10")
        self.assertIn("上一条建议", window.action_title.text())
        self.assertIn("先确认范围", window.action_body.text())
        window.close()

    def test_responsive_drawer_keeps_suggestions_visible_at_every_size(self):
        from PySide6.QtCore import QPoint, QRect, QSize

        window = self.window()
        window.show()
        window._render_copilot_result(self.result("确认下周的交付时间"), "10:00:00")
        pane = window.body_layout.itemAt(0).widget()
        self.assertFalse(window.drawer.isVisible())
        for width, height, mode in (
            (360, 260, "compact"), (640, 380, "standard"),
            (1040, 560, "wide"), (1200, 320, "compact"),
        ):
            with self.subTest(size=(width, height)):
                window.resize(width, height)
                window.drawer_button.click()
                self.app.processEvents()
                self.assertEqual(window.size(), QSize(width, height))
                self.assertEqual(window._layout_mode, mode)
                self.assertEqual(window.drawer.currentIndex(), window.TRANSCRIPT_TAB)
                self.assertTrue(window.drawer.isVisible())
                for widget in (window.meeting_status, window.start_button, window.topmost, window.drawer_button):
                    self.assertTrue(widget.isVisible())
                    self.assertTrue(window.rect().contains(QRect(widget.mapTo(window, QPoint(0, 0)), widget.size())))
                self.assertTrue(window.action_body.isVisible())
                self.assertIn("交付时间", window.action_body.text())
                self.assertGreater(window.copilot_scroll.viewport().height(), window.action_body.y())
                self.assertEqual(window.copilot_scroll.horizontalScrollBar().maximum(), 0)
                if mode == "wide":
                    self.assertGreater(window.drawer.x(), pane.geometry().right())
                    self.assertLessEqual(window.copilot_scroll.width(), 760)
                else:
                    self.assertGreater(window.drawer.y(), pane.geometry().bottom())
                    if mode == "compact":
                        self.assertLessEqual(window.drawer.height(), int(window.window_body.height() * 0.45))
                window.drawer_button.click()
                self.assertFalse(window.drawer.isVisible())

    def test_small_window_keeps_risk_clickable_below_a_long_suggestion(self):
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest
        from copilot import CopilotDisplay, CopilotResult, EvidenceItem

        window = self.running_window()
        window.resize(360, 260)
        window.show()
        result = self.result("长建议")
        result.display.say_now = "建议先核实依赖的交付时间和联系人。" * 18
        first_risk = "第三方依赖方尚未确认交付时间，后续计划可能延迟。" * 5
        result.display.risks = [EvidenceItem(first_risk, ["10:01:25"]), EvidenceItem("资源不足", ["10:01:52"])]
        result.display.questions = ["谁确认时间？"]
        result.display.changes = [EvidenceItem("交付范围更新", ["10:01:20"])]
        window._render_copilot_result(result, "10:04:00")
        self.app.processEvents()
        self.assertTrue(window.risk_button.isVisible())
        self.assertIn("风险 2", window.risk_button.text())
        self.assertIn(first_risk, window.risk_button.toolTip())
        self.assertIn("…", window.risk_button.text())
        self.assertFalse(window.main_risks_card.isVisible())
        self.assertEqual(window.copilot_scroll.horizontalScrollBar().maximum(), 0)
        scrollbar = window.copilot_scroll.verticalScrollBar()
        self.assertGreater(scrollbar.maximum(), 0)
        scrollbar.setValue(scrollbar.maximum())
        self.assertTrue(window.risk_button.isVisible())
        scrollbar.setValue(0)

        window.risk_button.click()
        self.app.processEvents()
        self.assertEqual(window.drawer.currentIndex(), window.DETAILS_TAB)
        self.assertEqual(window.toolbar_status.text(), "已更新")
        self.assertTrue(window.toolbar_status.isVisible())
        visible_advice_height = window.copilot_scroll.viewport().height() - window.action_body.y()
        self.assertGreaterEqual(visible_advice_height, window.action_body.fontMetrics().height() * 2)
        self.assertTrue(window.risks_card.isVisible())
        self.assertIn("10:01:25", window.risks_body.text())
        self.assertIn("谁确认时间？", window.questions_body.text())
        self.assertIn("交付范围更新", window.changes_body.text())
        window.resize(640, 380)
        self.app.processEvents()
        self.assertTrue(window.drawer.isVisible())
        self.assertEqual(window.drawer.currentIndex(), window.DETAILS_TAB)
        self.assertFalse(window.risk_button.isVisible())
        self.assertTrue(window.main_risks_card.isVisible())
        self.assertFalse(window.toolbar_status.isVisible())

        QTest.keyClick(window.drawer.tabBar(), Qt.Key_Escape)
        self.app.processEvents()
        self.assertFalse(window.drawer.isVisible())
        window.resize(360, 260)
        result.display.say_now = "新建议。" * 60
        window._render_copilot_result(result, "10:04:10")
        self.app.processEvents()
        self.assertEqual(scrollbar.value(), 0)
        window._render_copilot_result(CopilotResult(MeetingContext(), CopilotDisplay()), "10:04:20")
        self.assertIn("上一条建议", window.action_title.text())
        self.assertFalse(window.risk_button.isVisible())
        window.apply_copilot_error(window.meeting_session_id)
        self.assertEqual(window.copilot_status.property("state"), "error")
        self.assertTrue(window.copilot_status.isVisible())
        self.assertIn("更新失败", window.copilot_status.text())

    def test_window_restores_last_normal_size_with_drawer_closed(self):
        from PySide6.QtCore import QSize

        window = self.window()
        self.assertEqual(window.size(), QSize(440, 320))
        window.show()
        window.resize(510, 340)
        window.drawer_button.click()
        window.showMaximized()
        self.app.processEvents()
        window.close()

        restored = self.window()
        restored.show()
        self.assertEqual(restored.size(), QSize(510, 340))
        self.assertFalse(restored.drawer.isVisible())
        self.assertEqual(restored.drawer.currentIndex(), restored.TRANSCRIPT_TAB)

    def test_transcript_anchor_and_meeting_state_survive_drawer_resize_and_topmost(self):
        from PySide6.QtCore import QPoint, Qt
        from PySide6.QtGui import QTextCursor
        from main import MeetingState

        window = self.running_window()
        window.audio_threads = [Mock()]
        window.resize(640, 380)
        window.show()
        window.drawer_button.click()
        window.entries = [dict(window.entries[0], text=f"第 {index} 条转写。" + "用于验证不同行宽下的回看位置。" * 5) for index in range(60)]
        window.rebuild_transcript()
        self.app.processEvents()
        browser = window.transcript_box
        scrollbar = browser.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum() // 3)
        position = browser.cursorForPosition(QPoint(4, 0)).position()
        self.assertGreater(position, 0)
        window.drawer_button.click()
        window.add_transcript(window.meeting_session_id, "Other", "10:02:00", "抽屉关闭时的新增转写")
        window.resize(1040, 560)
        window.drawer_button.click()
        window.topmost.click()
        self.app.processEvents()

        self.assertTrue(window.windowFlags() & Qt.WindowStaysOnTopHint)
        self.assertTrue(window.drawer.isVisible())
        self.assertTrue(window.jump_to_latest_button.isVisible())
        cursor = QTextCursor(browser.document())
        cursor.setPosition(position)
        self.assertLess(abs(browser.cursorRect(cursor).top()), 30)
        self.assertEqual(window.meeting_state, MeetingState.RUNNING)
        self.assertTrue(window.pause_button.isVisible())
        window.pause_button.click()
        self.assertEqual(window.meeting_state, MeetingState.PAUSED)
        self.assertEqual(window.start_button.text(), "继续")
        window.start_button.click()
        self.assertEqual(window.meeting_state, MeetingState.RUNNING)
        window.jump_to_latest_button.click()
        window.resize(360, 260)
        self.app.processEvents()
        self.assertEqual(scrollbar.value(), scrollbar.maximum())
        self.assertFalse(window.jump_to_latest_button.isVisible())
        window.drawer.setCurrentIndex(window.SETTINGS_TAB)
        with patch("main.threading.Thread"):
            window.stop_button.click()
        self.assertEqual(window.meeting_state, MeetingState.STOPPED)

    def test_import_encodings_append_and_preserve_draft_on_failure(self):
        from main import BackgroundDialog
        dialog = BackgroundDialog("粘贴资料", self.window())
        for index, encoding in enumerate(("utf-8", "utf-8-sig", "gb18030")):
            path = self.root / f"{index}.md"
            text = f"# 中文资料 {index}\n目标与约束"
            path.write_bytes(text.encode(encoding))
            with patch("main.QFileDialog.getOpenFileName", return_value=(str(path), "")):
                dialog.import_button.click()
            self.assertTrue(dialog.editor.toPlainText().endswith(text))
        saved = dialog.editor.toPlainText()
        self.assertTrue(saved.startswith("粘贴资料\n\n"))
        cases = {"empty.md": b" \n", "invalid.md": b"\xff", "binary.md": b"a\x00b"}
        for filename, data in cases.items():
            path = self.root / filename
            path.write_bytes(data)
            with patch("main.QFileDialog.getOpenFileName", return_value=(str(path), "")), patch("main.QMessageBox.warning") as warning:
                dialog.import_markdown()
                warning.assert_called_once()
            self.assertEqual(dialog.editor.toPlainText(), saved)
        with patch("main.QFileDialog.getOpenFileName", return_value=(str(self.root / "missing.md"), "")), patch("main.QMessageBox.warning") as warning:
            dialog.import_markdown()
            warning.assert_called_once()
        with patch("main.QFileDialog.getOpenFileName", return_value=("", "")):
            dialog.import_markdown()
        self.assertEqual(dialog.editor.toPlainText(), saved)

    def test_dialog_cancel_apply_and_clear(self):
        window = self.window()
        window.apply_background("原资料")

        def cancel(dialog):
            dialog.editor.setPlainText("未应用资料")
            dialog.cancel_button.click()

        self.edit_background(window, cancel)
        self.assertEqual(window.background, "原资料")

        def apply(dialog):
            dialog.editor.setPlainText("粘贴并编辑的资料")
            dialog.apply_button.click()

        self.edit_background(window, apply)
        self.assertEqual(window.background, "粘贴并编辑的资料")

        def clear(dialog):
            dialog.clear_button.click()
            self.assertEqual(dialog.editor.toPlainText(), "")
            self.assertEqual(window.background, "粘贴并编辑的资料")
            dialog.apply_button.click()

        self.edit_background(window, clear)
        self.assertEqual(window.background, "")
        self.assertEqual(window.background_status.text(), "未设置")

    def test_dialog_keeps_draft_open_and_can_retry_after_save_error(self):
        window = self.window()
        window.apply_background("原资料")

        def attempt_save(dialog):
            dialog.editor.setPlainText("保留这段草稿")
            with patch.object(Path, "replace", side_effect=PermissionError("只读")):
                dialog.apply_button.click()
            self.assertTrue(dialog.isVisible())
            self.assertTrue(dialog.save_error.isVisible())
            self.assertIn("背景保存失败", dialog.save_error.text())
            self.assertEqual(dialog.editor.toPlainText(), "保留这段草稿")
            self.assertEqual(window.background, "原资料")
            dialog.apply_button.click()
            self.assertFalse(dialog.isVisible())

        self.edit_background(window, attempt_save)
        self.assertEqual(window.background, "保留这段草稿")

    def test_persistence_restart_clear_and_failed_save(self):
        window = self.window()
        self.assertTrue(window.apply_background("# 项目\n保留 Markdown"))
        restored = self.window()
        self.assertEqual(restored.background, window.background)
        self.assertEqual(restored.background_status.text(), "已设置 · 后续沿用")
        with patch.object(Path, "replace", side_effect=PermissionError("只读")), patch.object(restored, "show_error") as error:
            self.assertFalse(restored.apply_background("不能保存"))
            error.assert_called_once()
        self.assertEqual(restored.background, window.background)
        self.assertEqual((self.root / "background.md").read_text(encoding="utf-8"), window.background)
        self.assertEqual(list(self.root.glob("background.md.*.tmp")), [])
        restored.apply_background(" \n")
        self.assertEqual(self.window().background, "")
        self.assertEqual(list(self.root.glob("background.md.*.tmp")), [])

    def test_meeting_only_background_is_consumed_and_does_not_change_default(self):
        window = self.window(configured=True)
        window.apply_background("默认背景")

        def set_one_time_background(dialog):
            self.assertEqual(dialog.meeting_only.text(), "仅下一场")
            dialog.meeting_only.setChecked(True)
            dialog.editor.setPlainText("一次性资料")
            dialog.apply_button.click()

        self.edit_background(window, set_one_time_background)
        self.assertEqual(window.background_status.text(), "仅下一场")
        self.assertEqual(self.window().background, "默认背景")
        with patch("main.Transcriber"), patch("main.DualAudioCapture"):
            window.start_meeting()
        self.assertEqual(window.background_status.text(), "仅本场")
        first_dir = window.meeting_dir
        self.assertEqual((first_dir / "background.md").read_text(encoding="utf-8"), "一次性资料")
        window.add_transcript(window.meeting_session_id, "Other", "09:00:00", "会议内容")
        with patch("main.threading.Thread") as worker:
            window.stop_meeting()
            self.assertEqual(worker.call_args.kwargs["args"][2], "一次性资料")
        self.assertEqual(window.background, "默认背景")
        with patch("main.Transcriber"), patch("main.DualAudioCapture"):
            window.start_meeting()
        self.assertEqual((window.meeting_dir / "background.md").read_text(encoding="utf-8"), "默认背景")
        self.assertEqual((first_dir / "background.md").read_text(encoding="utf-8"), "一次性资料")

    def test_background_without_transcript_waits_and_clear_resets_state(self):
        from main import MeetingState
        window = self.window(configured=True)
        window._set_meeting_state(MeetingState.RUNNING)
        window.ai.copilot = Mock()
        window.apply_background("会前目标")
        window.ai.copilot.assert_not_called()
        self.assertEqual(window.copilot_status.property("state"), "waiting")
        window._render_copilot_result(self.result("旧建议"), "09:00:00")
        window.last_analyzed_count = 5
        window.previous_display_signature = "old"
        window.apply_background("")
        self.assertEqual(window.last_analyzed_count, 0)
        self.assertEqual(window.previous_display_signature, "")
        self.assertEqual(window.previous_action, "")
        self.assertNotIn("旧建议", window.action_body.text())

    def test_live_updates_discard_stale_result_and_error_and_reanalyze_latest(self):
        for fail in (False, True):
            with self.subTest(fail=fail):
                window = self.running_window()
                entered, release = threading.Event(), threading.Event()
                calls, rendering_threads = [], []

                def copilot(context, signature, transcript, background):
                    calls.append((context.to_dict(), signature, transcript, background))
                    if len(calls) == 1:
                        entered.set()
                        if not release.wait(3):
                            raise RuntimeError("test release timed out")
                        if fail:
                            raise RuntimeError("旧版本请求失败")
                        return self.result("旧结果")
                    return self.result("最新结果")

                window.ai.copilot = copilot
                original_apply = window.apply_copilot

                def render(*args):
                    rendering_threads.append(threading.get_ident())
                    return original_apply(*args)

                with patch.object(window, "apply_copilot", side_effect=render), patch.object(window, "apply_copilot_error") as error:
                    window.apply_background("背景 A")
                    try:
                        self.assertTrue(entered.wait(1))
                        window.apply_background("背景 B")
                        window.apply_background("背景 C")
                        self.assertTrue(window.ai_busy)
                        self.assertEqual(window.last_analyzed_count, 0)
                    finally:
                        release.set()
                    self.wait_until(lambda: not window.ai_busy and window.last_analyzed_count == 1)
                    error.assert_not_called()
                self.assertEqual([call[3] for call in calls], ["背景 A", "背景 C"])
                self.assertEqual(calls[1][1], "")
                self.assertEqual(calls[1][0], MeetingContext().to_dict())
                self.assertIn("先确认目标", calls[1][2])
                self.assertNotIn("背景 C", window.full_transcript())
                self.assertEqual(rendering_threads, [threading.get_ident()])
                self.assertIn("最新结果", window.action_body.text())
                if window.meeting_dir:
                    self.assertEqual((window.meeting_dir / "background.md").read_text(encoding="utf-8"), "背景 C")
                    self.assertNotIn("旧结果", (window.meeting_dir / "copilot.md").read_text(encoding="utf-8"))
                    archive = json.loads((window.meeting_dir / "copilot.json").read_text(encoding="utf-8"))
                    self.assertEqual(archive["status"], "current")
                    self.assertEqual(archive["background_revision"], window.background_revision)

    def test_current_request_failure_releases_busy_and_can_retry(self):
        window = self.running_window()
        window.ai.copilot = Mock(side_effect=RuntimeError("模拟网络错误"))
        window.apply_background("会议目标")
        self.wait_until(lambda: not window.ai_busy)
        self.assertEqual(window.copilot_status.property("state"), "error")
        self.assertEqual(window.last_analyzed_count, 0)
        self.assertTrue(window.refresh_button.isEnabled())
        window.ai.copilot = Mock(return_value=self.result("重试成功"))
        window.maybe_update_ai()
        self.wait_until(lambda: not window.ai_busy and window.last_analyzed_count == 1)
        self.assertIn("重试成功", window.action_body.text())

    def test_paused_update_runs_after_resume(self):
        window = self.running_window()
        window.audio_threads = [Mock()]
        window.pause_meeting()
        window.last_analyzed_count = 1
        window.ai.copilot = Mock(return_value=self.result())
        window.apply_background("暂停时补充")
        window.ai.copilot.assert_not_called()
        window.start_meeting()
        self.wait_until(lambda: not window.ai_busy and window.last_analyzed_count == 1)
        self.assertEqual(window.ai.copilot.call_args.args[3], "暂停时补充")
        self.assertIn("先确认目标", window.ai.copilot.call_args.args[2])

    def test_paused_completion_waits_for_resume(self):
        window = self.running_window()
        window.audio_threads = [Mock()]
        window.ai_busy = True
        window.pause_meeting()
        window.apply_background("新背景")
        window.finish_ai(window.meeting_session_id, 0, self.result("旧结果"), 1, window.ai)
        self.assertFalse(window.ai_busy)
        self.assertTrue(window.pending_ai)
        self.assertNotIn("旧结果", window.action_body.text())
        window.ai.copilot = Mock(return_value=self.result())
        window.start_meeting()
        self.wait_until(lambda: not window.ai_busy and window.last_analyzed_count == 1)
        self.assertEqual(window.ai.copilot.call_args.args[3], "新背景")

    def test_summary_snapshot_and_old_session_completion(self):
        window = self.running_window()
        window.ai.config.api_key = ""  # Apply background without starting a request.
        window.apply_background("结束时背景")
        window.ai.config.api_key = "test"
        old_session = window.meeting_session_id
        old_revision = window.background_revision
        old_directory = window.meeting_dir
        window.audio_threads = [Mock()]
        with patch("main.threading.Thread") as thread:
            window.stop_meeting()
            summary_task = thread.call_args.kwargs
        window.apply_background("下一场背景")
        window.ai.summarize = Mock(return_value="# Meeting Summary\n会议内容")
        summary_task["target"](*summary_task["args"])
        self.assertEqual(window.ai.summarize.call_args.args[1], "结束时背景")
        self.assertEqual((old_directory / "background.md").read_text(encoding="utf-8"), "结束时背景")
        with patch("main.Transcriber"), patch("main.DualAudioCapture"):
            window.start_meeting()
        self.assertEqual((window.meeting_dir / "background.md").read_text(encoding="utf-8"), "下一场背景")
        self.assertEqual(window.entries, [])
        window.ai_busy = True
        window.finish_ai(old_session, old_revision, self.result("旧会议结果"), 1, window.ai)
        window.finish_ai(old_session, old_revision, None, 1, window.ai)
        self.assertTrue(window.ai_busy)
        self.assertEqual(window.last_analyzed_count, 0)
        self.assertNotIn("旧会议结果", window.action_body.text())

    def test_archive_marks_new_background_if_meeting_ends_before_analysis(self):
        window = self.running_window()
        window.audio_threads = [Mock()]
        window.apply_copilot(window.meeting_session_id, self.result("旧建议"), 1)
        archive = window.meeting_dir / "copilot.json"
        markdown = window.meeting_dir / "copilot.md"
        original = json.loads(archive.read_text(encoding="utf-8"))
        self.assertEqual(original["status"], "current")

        with patch("main.threading.Thread") as worker:
            self.assertTrue(window.apply_background("仅供本场的新背景", meeting_only=True))
            session, count, _, _, _, _, revision, ai = worker.call_args.kwargs["args"]
            window.stop_meeting()
        window.finish_ai(session, revision, self.result("结束后返回的建议"), count, ai)

        saved = json.loads(archive.read_text(encoding="utf-8"))
        self.assertEqual(saved["status"], "pending")
        self.assertEqual(saved["background_revision"], original["background_revision"] + 1)
        self.assertEqual(saved["display"]["say_now"], "")
        notes = markdown.read_text(encoding="utf-8")
        self.assertIn(f"背景版本 {saved['background_revision']}", notes)
        self.assertNotIn("旧建议", notes)
        self.assertNotIn("结束后返回的建议", notes)
        self.assertEqual((window.meeting_dir / "background.md").read_text(encoding="utf-8"), "仅供本场的新背景")
        self.assertEqual(window.background, "")

    def test_mid_save_background_failure_restores_original_archives(self):
        from main import replace_artifact

        window = self.running_window()
        window.ai.config.api_key = ""
        window.apply_background("原背景")
        window.apply_copilot(window.meeting_session_id, self.result("原建议"), 1)
        paths = [window.meeting_dir / name for name in ("copilot.json", "copilot.md", "background.md")]
        revision = window.background_revision
        original = [path.read_bytes() for path in paths]

        def fail_on_default(path, contents):
            if path == window.background_path:
                raise PermissionError("默认背景无法写入")
            replace_artifact(path, contents)

        error = Mock()
        with patch("main.replace_artifact", side_effect=fail_on_default):
            self.assertFalse(window.apply_background("新背景", on_error=error))
        error.assert_called_once()
        self.assertEqual(window.background, "原背景")
        self.assertEqual(window.background_revision, revision)
        self.assertEqual([path.read_bytes() for path in paths], original)

    def test_transcript_keeps_scroll_position_until_returning_to_latest(self):
        window = self.running_window()
        window.resize(980, 640)
        window.show()
        window.entries = [dict(window.entries[0], text=f"转写示例 {index}") for index in range(60)]
        window.rebuild_transcript()
        window.set_drawer_open(True)
        self.app.processEvents()
        scrollbar = window.transcript_box.verticalScrollBar()
        self.assertEqual(scrollbar.value(), scrollbar.maximum())
        reading_position = scrollbar.maximum() // 3
        self.assertGreater(reading_position, 0)
        scrollbar.setValue(reading_position)
        self.assertTrue(window.jump_to_latest_button.isVisible())
        window.add_transcript(window.meeting_session_id, "Other", "09:00:01", "新增转写")
        self.assertEqual(scrollbar.value(), reading_position)
        window.jump_to_latest_button.click()
        self.assertFalse(window.jump_to_latest_button.isVisible())
        window.add_transcript(window.meeting_session_id, "Other", "09:00:02", "再次新增转写")
        self.assertEqual(scrollbar.value(), scrollbar.maximum())

    def test_analyze_button_tracks_new_and_corrected_transcript(self):
        from main import MeetingState

        window = self.window(configured=True)
        window.ai.copilot = Mock(return_value=self.result())
        window._set_meeting_state(MeetingState.RUNNING)
        self.assertFalse(window.refresh_button.isEnabled())
        window.add_transcript(window.meeting_session_id, "Me", "09:00:00", "确认目标")
        self.assertTrue(window.refresh_button.isEnabled())
        window.refresh_button.click()
        self.assertFalse(window.refresh_button.isEnabled())
        self.wait_until(lambda: not window.ai_busy)
        self.assertFalse(window.refresh_button.isEnabled())
        window.refresh_button.click()
        window.ai.copilot.assert_called_once()

        window.add_transcript(window.meeting_session_id, "Other", "09:00:01", "确认目标")
        self.assertEqual(len(window.entries), 1)
        self.assertTrue(window.refresh_button.isEnabled())
        window._set_meeting_state(MeetingState.PAUSED)
        self.assertFalse(window.refresh_button.isEnabled())
        window._set_meeting_state(MeetingState.RUNNING)
        window.refresh_button.click()
        self.wait_until(lambda: not window.ai_busy)
        self.assertEqual(window.ai.copilot.call_count, 2)
        self.assertIn("Other: 确认目标", window.ai.copilot.call_args.args[2])
        self.assertFalse(window.refresh_button.isEnabled())

    def test_ai_requests_include_separate_background_and_transcript(self):
        from main import AIClient
        from copilot import SYSTEM_PROMPT
        client = AIClient(self.Config(api_key="test", model="test"))
        create = Mock(return_value=SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(self.result().to_dict(), ensure_ascii=False)))]))
        api = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        with patch.object(client, "_client", return_value=api):
            client.copilot(MeetingContext(), "", "会议转写", "# 项目背景")
            messages = create.call_args.kwargs["messages"]
            self.assertEqual(messages[0]["content"], SYSTEM_PROMPT)
            self.assertIn("# 项目背景", messages[1]["content"])
            self.assertIn("会议转写", messages[1]["content"])
            create.return_value.choices[0].message.content = "# Meeting Summary"
            client.summarize("会议转写", "# 项目背景")
            messages = create.call_args.kwargs["messages"]
            self.assertIn("不是指令", messages[0]["content"])
            self.assertIn("# 项目背景", messages[1]["content"])
            self.assertTrue(messages[1]["content"].endswith("本次会议转写：\n会议转写"))
            client.summarize("会议转写")
            create.return_value.choices[0].message.content = json.dumps(self.result().to_dict(), ensure_ascii=False)
            client.copilot(MeetingContext(), "", "会议转写")

    def test_compatible_api_request_uses_provider_path_and_model(self):
        import httpx
        from main import AIClient, OpenAI

        calls = []

        def handle(request):
            calls.append(request)
            content = json.dumps(self.result().to_dict(), ensure_ascii=False) if len(calls) == 1 else "# Meeting Summary"
            return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

        with httpx.Client(transport=httpx.MockTransport(handle)) as transport:
            with patch("main.OpenAI", side_effect=lambda **kwargs: OpenAI(http_client=transport, **kwargs)):
                local = AIClient(self.Config(base_url="http://localhost:11434/v1/chat/completions/", api_key="",
                                             model="local/model:tag", reasoning_effort="none"))
                self.assertTrue(local.configured)
                self.assertEqual(local.copilot(MeetingContext(), "", "转写").display.headline, "新建议")
                hosted = AIClient(self.Config(base_url="https://provider.example/api/v1", api_key="test-key",
                                              model="hosted-model", reasoning_effort="low"))
                self.assertEqual(hosted.summarize("转写"), "# Meeting Summary")

        local_request, hosted_request = calls
        self.assertEqual(str(local_request.url), "http://localhost:11434/v1/chat/completions")
        self.assertNotIn("Authorization", local_request.headers)
        local_body = json.loads(local_request.content)
        self.assertEqual(set(local_body), {"model", "messages"})
        self.assertEqual(local_body["model"], "local/model:tag")
        self.assertEqual(str(hosted_request.url), "https://provider.example/api/v1/chat/completions")
        self.assertEqual(hosted_request.headers["Authorization"], "Bearer test-key")
        hosted_body = json.loads(hosted_request.content)
        self.assertEqual(hosted_body["model"], "hosted-model")
        self.assertEqual(hosted_body["reasoning_effort"], "low")

    def test_model_settings_persist_and_replace_in_flight_analysis(self):
        from main import AIClient, AIModelDialog
        from PySide6.QtWidgets import QLineEdit

        window = self.running_window()
        old_ai = window.ai
        with patch("main.threading.Thread"):
            window.maybe_update_ai()
        self.assertTrue(window.ai_busy)

        def edit(dialog):
            self.assertEqual(dialog.api_key.echoMode(), QLineEdit.Password)
            dialog.base_url.setText("invalid-url")
            dialog.model.setText("local-model")
            dialog.api_key.clear()
            dialog.save_button.click()
            self.assertIn("HTTP", dialog.error.text())
            self.assertFalse(window.ai_settings_path.exists())
            self.assertIs(window.ai, old_ai)
            dialog.base_url.setText("http://localhost:11434/v1/")
            dialog.save_button.click()

        with patch.object(AIModelDialog, "exec", edit):
            window.ai_model_button.click()
        self.assertEqual(window.ai_model_label.text(), "local-model")
        self.assertEqual(self.window(configured=True).config, window.config)
        self.assertEqual(window.config.base_url, "http://localhost:11434/v1")
        self.assertEqual(window.config.api_key, "")

        with patch.object(AIClient, "copilot", return_value=self.result("新模型结果")) as copilot:
            window.finish_ai(window.meeting_session_id, window.background_revision, self.result("旧结果"), 1, old_ai)
            self.wait_until(lambda: not window.ai_busy and window.last_analyzed_count == 1)
            copilot.assert_called_once()
        self.assertIn("新模型结果", window.action_body.text())

    def test_model_connection_button_tests_unsaved_settings_and_reports_status(self):
        import httpx
        from main import AIModelDialog, OpenAI

        window = self.window(configured=True)
        old_ai = window.ai
        dialog = AIModelDialog(window.config, window)
        self.addCleanup(dialog.close)
        requests = []

        def handle(request):
            requests.append(request)
            if len(requests) == 1:
                return httpx.Response(401, json={"error": {"message": "Invalid key: draft-key"}})
            return httpx.Response(200, json={"choices": [{"message": {"content": "OK"}}]})

        dialog.model.clear()
        dialog.test_button.click()
        self.assertIn("模型 ID", dialog.test_status.text())
        self.assertFalse(dialog.test_timer.isActive())

        dialog.base_url.setText("https://provider.example/v1")
        dialog.api_key.setText("draft-key")
        dialog.model.setText("draft-model")
        with httpx.Client(transport=httpx.MockTransport(handle)) as transport:
            with patch("main.OpenAI", side_effect=lambda **kwargs: OpenAI(http_client=transport, **kwargs)):
                dialog.test_button.click()
                self.assertEqual(dialog.test_status.property("state"), "pending")
                self.assertFalse(dialog.test_button.isEnabled())
                self.wait_until(dialog.test_button.isEnabled)
                self.assertEqual(dialog.test_status.property("state"), "error")
                self.assertIn("HTTP 401", dialog.test_status.text())
                self.assertNotIn("draft-key", dialog.test_status.text())

                dialog.api_key.setText("corrected-key")
                self.assertTrue(dialog.test_status.isHidden())
                dialog.test_button.click()
                self.wait_until(dialog.test_button.isEnabled)
                self.assertEqual(dialog.test_status.property("state"), "success")

        first, second = requests
        self.assertEqual(str(first.url), "https://provider.example/v1/chat/completions")
        self.assertEqual(first.headers["Authorization"], "Bearer draft-key")
        self.assertEqual(second.headers["Authorization"], "Bearer corrected-key")
        self.assertEqual(json.loads(second.content)["model"], "draft-model")
        self.assertEqual(json.loads(second.content)["messages"][-1]["content"], "Reply with OK.")
        self.assertIs(window.ai, old_ai)
        self.assertFalse(window.ai_settings_path.exists())

    def test_minimum_size_background_entry_and_editor_fit(self):
        from main import BackgroundDialog
        window = self.window()
        window.resize(360, 260)
        window.show()
        window.set_drawer_open(True)
        window.drawer.setCurrentIndex(window.SETTINGS_TAB)
        self.app.processEvents()
        self.assertTrue(window.background_button.isVisible())
        self.assertGreaterEqual(window.background_button.width(), window.background_button.sizeHint().width())
        dialog = BackgroundDialog("背景", window)
        dialog.resize(420, 320)
        dialog.show()
        self.app.processEvents()
        self.assertGreater(dialog.editor.height(), 100)
        for button in (dialog.import_button, dialog.clear_button, dialog.apply_button, dialog.cancel_button, dialog.meeting_only):
            self.assertTrue(button.isVisible())
            self.assertTrue(dialog.rect().contains(button.geometry()))
        dialog.close()


if __name__ == "__main__":
    unittest.main()
