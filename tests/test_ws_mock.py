"""End-to-end WebSocket smoke test; does not download or execute models."""

import os
import unittest

os.environ["MOCK_MODE"] = "1"
os.environ["RENDER_DEBOUNCE_MS"] = "5"
os.environ["MOCK_RENDER_STEPS"] = "2"
os.environ["MOCK_RENDER_STEP_SECONDS"] = "0.001"

from fastapi.testclient import TestClient

from app.server import app


class WebSocketMockTest(unittest.TestCase):
    def test_text_to_mock_image(self):
        with TestClient(app) as client:
            self.assertEqual(client.get("/").status_code, 200)
            self.assertTrue(client.get("/healthz").json()["ready"])
            with client.websocket_connect("/ws") as ws:
                ready = ws.receive_json()
                self.assertEqual(ready["type"], "ready")
                self.assertTrue(ready["session_id"])
                ws.send_json({"type": "text", "value": "画一只猫"})
                ws.send_json({"type": "text", "value": "坐在雪地上"})
                seen = []
                for _ in range(20):
                    event = ws.receive_json()
                    seen.append(event["type"])
                    if event["type"] == "image":
                        self.assertIn("snowy", event["prompt"])
                        self.assertGreater(len(event["png_base64"]), 100)
                        break
                else:
                    self.fail("No image event; seen: " + str(seen))

    def test_new_instruction_cancels_active_render(self):
        os.environ["MOCK_RENDER_STEPS"] = "30"
        os.environ["MOCK_RENDER_STEP_SECONDS"] = "0.005"
        with (
            TestClient(app) as client,
            client.websocket_connect("/ws?session_id=cancel-test-session") as ws,
        ):
            ws.receive_json()  # ready
            ws.receive_json()  # session_state
            ws.send_json({"type": "text", "value": "画一只猫坐在草地上"})
            for _ in range(12):
                if ws.receive_json()["type"] == "working":
                    break
            else:
                self.fail("first render did not start")
            ws.send_json({"type": "text", "value": "不对换成雪地"})
            seen_cancel = False
            for _ in range(30):
                event = ws.receive_json()
                seen_cancel |= event["type"] == "cancelled"
                if event["type"] == "image":
                    self.assertIn("雪地", event["prompt"])
                    self.assertTrue(seen_cancel)
                    break
            else:
                self.fail("latest image was not produced")

    def test_session_reconnect_restores_image(self):
        os.environ["MOCK_RENDER_STEPS"] = "2"
        os.environ["MOCK_RENDER_STEP_SECONDS"] = "0.001"
        session_id = "restore-test-session"
        with TestClient(app) as client:
            with client.websocket_connect("/ws?session_id=" + session_id) as ws:
                ws.receive_json()
                ws.receive_json()
                ws.send_json({"type": "text", "value": "画一只蓝色机器人"})
                for _ in range(20):
                    if ws.receive_json()["type"] == "image":
                        break
                else:
                    self.fail("initial image was not produced")
            with client.websocket_connect("/ws?session_id=" + session_id) as ws:
                ready = ws.receive_json()
                state = ws.receive_json()
                self.assertTrue(ready["restored"])
                self.assertEqual(state["type"], "session_state")
                self.assertIn("png_base64", state)
                self.assertIn("机器人", state["prompt"])

    def test_audio_config_rejects_non_mono_or_non_s16le(self):
        with TestClient(app) as client, client.websocket_connect("/ws") as ws:
            ws.receive_json()
            ws.receive_json()
            ws.send_json(
                {
                    "type": "audio_config",
                    "sample_rate": 48_000,
                    "format": "f32",
                    "channels": 2,
                }
            )
            event = ws.receive_json()
            self.assertEqual(event["type"], "error")
            self.assertIn("mono s16le", event["message"])

    def test_undo_during_active_edit_keeps_displayed_image(self):
        os.environ["MOCK_RENDER_STEPS"] = "2"
        os.environ["MOCK_RENDER_STEP_SECONDS"] = "0.001"
        with (
            TestClient(app) as client,
            client.websocket_connect("/ws?session_id=undo-pending-session") as ws,
        ):
            ws.receive_json()
            ws.receive_json()
            ws.send_json({"type": "text", "value": "画一只猫坐在草地上"})
            for _ in range(30):
                initial = ws.receive_json()
                if initial["type"] == "image":
                    break
            else:
                self.fail("initial image was not produced")
            os.environ["MOCK_RENDER_STEPS"] = "30"
            os.environ["MOCK_RENDER_STEP_SECONDS"] = "0.005"
            ws.send_json({"type": "text", "value": "把天空改成粉色"})
            for _ in range(20):
                if ws.receive_json()["type"] == "working":
                    break
            else:
                self.fail("edit did not start")
            ws.send_json({"type": "undo"})
            for _ in range(30):
                event = ws.receive_json()
                if event["type"] == "image" and event.get("restored"):
                    self.assertEqual(event["prompt"], initial["prompt"])
                    break
            else:
                self.fail("undo did not restore the published image")


if __name__ == "__main__":
    unittest.main()
