import json
import os
import unittest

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


@unittest.skipUnless(os.environ.get("RUN_QT_TESTS") == "1", "set RUN_QT_TESTS=1 to run Qt offscreen tests")
class CopilotUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from main import Config, MainWindow
        cls.app = QApplication.instance() or QApplication([])
        cls.Config = Config
        cls.MainWindow = MainWindow

    def test_no_update_downgrades_previous_action(self):
        from copilot import CopilotDisplay, CopilotResult, MeetingContext
        window = self.MainWindow(self.Config(api_key="", model=""))
        action = CopilotResult(MeetingContext(), CopilotDisplay(update_type="action_required", headline="回应", say_now="先确认范围。"))
        window._render_copilot_result(action, "10:00:00")
        none = CopilotResult(MeetingContext(), CopilotDisplay(update_type="none"))
        window._render_copilot_result(none, "10:00:10")
        self.assertIn("上一条建议", window.action_title.text())
        self.assertIn("先确认范围", window.action_body.text())
        window.close()


if __name__ == "__main__":
    unittest.main()
