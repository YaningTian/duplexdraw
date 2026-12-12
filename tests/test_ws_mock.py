"""End-to-end WebSocket smoke test; does not download or execute models."""

import asyncio
import os
import time
import unittest
from unittest.mock import patch

os.environ["MOCK_MODE"] = "1"
os.environ["RENDER_DEBOUNCE_MS"] = "5"
os.environ["MOCK_RENDER_STEPS"] = "2"
os.environ["MOCK_RENDER_STEP_SECONDS"] = "0.001"

from fastapi.testclient import TestClient

from app.audio import SpeechSignal
from app.engines import ASRSession, FinalASRHypothesis
from app.incremental import IncrementalPlanner
from app.scene import local_decision
from app.server import (
    OfflineASRAdmission,
    app,
    pack_audio_frame,
    sanitize_capture_settings,
)


class AlwaysSpeechSegmenter:
    def __init__(self, *args, **kwargs):
        del args, kwargs
        self.active = False

    def feed(self, pcm):
        del pcm
        if not self.active:
            self.active = True
            return [SpeechSignal("speech_start")]
        return []

    def force_end(self):
        self.active = False
        return [SpeechSignal("speech_end")]


def configure_audio(ws, epoch=1, sample_rate=16_000):
    ws.send_json(
        {
            "type": "audio_config",
            "audio_protocol": "ddpcm-v1",
            "stream_epoch": epoch,
            "sample_rate": sample_rate,
            "format": "s16le",
            "channels": 1,
        }
    )
    event = ws.receive_json()
    assert event["type"] == "audio_configured"


def configure_multilingual_audio(ws, language):
    ws.send_json(
        {
            "type": "audio_config",
            "audio_protocol": "ddpcm-v1",
            "stream_epoch": 1,
            "sample_rate": 48_000,
            "format": "s16le",
            "channels": 1,
            "language": language,
            "capture_settings": {"echo_cancellation": True, "sample_rate": 48_000},
        }
    )
    return ws.receive_json()


class WebSocketMockTest(unittest.TestCase):
    def test_capture_settings_reject_nonfinite_or_out_of_range_values(self):
        self.assertEqual(
            sanitize_capture_settings(
                {
                    "echo_cancellation": True,
                    "sample_rate": float("nan"),
                    "channel_count": 99,
                }
            ),
            {"echo_cancellation": True},
        )
        self.assertEqual(
            sanitize_capture_settings({"sample_rate": 48_000, "channel_count": 2}),
            {"sample_rate": 48_000, "channel_count": 2},
        )

    def test_offline_admission_never_queues_a_second_timed_out_job(self):
        admission = OfflineASRAdmission()
        self.assertTrue(admission.try_acquire())
        self.assertFalse(admission.try_acquire())
        admission.release()
        self.assertTrue(admission.try_acquire())
        admission.release()

    def test_language_and_capture_settings_are_optional_and_validated(self):
        with TestClient(app) as client, client.websocket_connect("/ws") as ws:
            ready = ws.receive_json()
            ws.receive_json()
            self.assertIn("asr_capabilities", ready)
            configured = configure_multilingual_audio(ws, "en")
            self.assertEqual(configured["language"], "en")
            self.assertTrue(configured["capture_settings"]["echo_cancellation"])

        with TestClient(app) as client, client.websocket_connect("/ws") as ws:
            ws.receive_json()
            ws.receive_json()
            self.assertEqual(
                configure_multilingual_audio(ws, "xx")["message"],
                "unsupported ASR language",
            )

        with TestClient(app) as client, client.websocket_connect("/ws") as ws:
            ws.receive_json()
            ws.receive_json()
            ws.send_text(
                '{"type":"audio_config","audio_protocol":"ddpcm-v1",'
                '"stream_epoch":1,"sample_rate":16000,"format":"s16le",'
                '"channels":1,"capture_settings":{"sample_rate":NaN}}'
            )
            self.assertEqual(ws.receive_json()["capture_settings"], {})
    def test_audio_requires_config_and_detects_sequence_gap(self):
        with TestClient(app) as client, client.websocket_connect("/ws") as ws:
            ready = ws.receive_json()
            ws.receive_json()
            self.assertTrue(ready["audio_config_required"])
            ws.send_bytes(bytes(160))
            self.assertEqual(ws.receive_json()["type"], "audio_config_required")
            configure_audio(ws)
            ws.send_bytes(pack_audio_frame(1, 1, bytes(160)))
            event = ws.receive_json()
            self.assertEqual(event["type"], "audio_resync_required")
            self.assertIn("sequence", event["reason"])

    def test_pure_silence_never_reaches_streaming_asr(self):
        class Recognizer:
            two_pass_ready = False

            def __init__(self):
                self.calls = []

            def create_session(self):
                return ASRSession(self)

            def recognize(self, pcm, cache, is_final):
                self.calls.append((len(pcm), is_final))
                return "幻觉文本"

        recognizer = Recognizer()
        with TestClient(app) as client:
            app.state.asr = recognizer
            with client.websocket_connect("/ws?session_id=silence-gate-test") as ws:
                ws.receive_json()
                ws.receive_json()
                configure_audio(ws)
                ws.send_bytes(pack_audio_frame(1, 0, bytes(19_200)))
                ws.send_json({"type": "flush"})
                ws.send_json({"type": "ping"})
                for _ in range(10):
                    if ws.receive_json()["type"] == "pong":
                        break
                self.assertEqual(recognizer.calls, [])

    def test_offline_second_pass_promotes_only_confirmed_transaction(self):
        class Recognizer:
            two_pass_ready = True

            def create_session(self):
                return ASRSession(self)

            def recognize(self, pcm, cache, is_final):
                return "北京街道" if not is_final else ""

            def recognize_final(self, pcm):
                self.assert_pcm = pcm
                return FinalASRHypothesis("上海街道。", 0.95)

        with patch("app.server.VoiceActivitySegmenter", AlwaysSpeechSegmenter), TestClient(app) as client:
            app.state.asr = Recognizer()
            with client.websocket_connect("/ws?session_id=offline-revision-test") as ws:
                ws.receive_json()
                ws.receive_json()
                configure_audio(ws)
                ws.send_bytes(pack_audio_frame(1, 0, bytes(19_200)))
                ws.send_json({"type": "flush"})
                saw_finalized = False
                published_prompts = []
                for _ in range(60):
                    event = ws.receive_json()
                    saw_finalized |= event["type"] == "asr_finalized"
                    if event["type"] == "image":
                        published_prompts.append(event["prompt"])
                    if event["type"] == "image" and "上海街道" in event["prompt"]:
                        self.assertNotIn("北京街道", event["prompt"])
                        break
                else:
                    self.fail("offline correction was not rendered")
                self.assertTrue(saw_finalized)
                transactions = app.state.sessions[
                    "offline-revision-test"
                ].semantic_ledger.recent()
                committed = [t for t in transactions if t["status"] == "committed"]
                self.assertEqual(len(committed), 1)
                self.assertIn("上海", committed[0]["text"])
                self.assertFalse(any("北京" in prompt for prompt in published_prompts))

    def test_offline_timeout_promotes_streaming_candidate(self):
        class Recognizer:
            two_pass_ready = True

            def create_session(self):
                return ASRSession(self)

            def recognize(self, pcm, cache, is_final):
                return "北京街道" if not is_final else ""

            def recognize_final(self, pcm):
                time.sleep(0.05)
                return FinalASRHypothesis("上海街道。", 0.95)

        old_timeout = os.environ.get("ASR_FINALIZATION_TIMEOUT_MS")
        os.environ["ASR_FINALIZATION_TIMEOUT_MS"] = "10"
        try:
            with patch(
                "app.server.VoiceActivitySegmenter", AlwaysSpeechSegmenter
            ), TestClient(app) as client:
                app.state.asr = Recognizer()
                with client.websocket_connect(
                    "/ws?session_id=offline-timeout-test"
                ) as ws:
                    ws.receive_json()
                    ws.receive_json()
                    configure_audio(ws)
                    ws.send_bytes(pack_audio_frame(1, 0, bytes(19_200)))
                    ws.send_json({"type": "flush"})
                    for _ in range(60):
                        event = ws.receive_json()
                        if event["type"] == "image":
                            self.assertIn("北京街道", event["prompt"])
                            self.assertNotIn("上海街道", event["prompt"])
                            break
                    else:
                        self.fail("streaming fallback was not promoted")
        finally:
            if old_timeout is None:
                os.environ.pop("ASR_FINALIZATION_TIMEOUT_MS", None)
            else:
                os.environ["ASR_FINALIZATION_TIMEOUT_MS"] = old_timeout

    def test_timed_out_offline_asr_does_not_queue_later_turns(self):
        class Recognizer:
            two_pass_ready = True

            def __init__(self):
                self.final_calls = 0

            def create_session(self):
                return ASRSession(self)

            def recognize(self, pcm, cache, is_final):
                return "北京街道" if not is_final else ""

            def recognize_final(self, pcm):
                del pcm
                self.final_calls += 1
                time.sleep(0.15)
                return FinalASRHypothesis("上海街道。", 0.95)

        old_timeout = os.environ.get("ASR_FINALIZATION_TIMEOUT_MS")
        os.environ["ASR_FINALIZATION_TIMEOUT_MS"] = "10"
        recognizer = Recognizer()
        try:
            with (
                patch("app.server.VoiceActivitySegmenter", AlwaysSpeechSegmenter),
                TestClient(app) as client,
            ):
                app.state.asr = recognizer
                with client.websocket_connect("/ws?session_id=offline-busy-test") as ws:
                    ws.receive_json()
                    ws.receive_json()
                    configure_audio(ws)
                    ws.send_bytes(pack_audio_frame(1, 0, bytes(19_200)))
                    ws.send_json({"type": "flush"})
                    time.sleep(0.03)
                    ws.send_bytes(pack_audio_frame(1, 1, bytes(19_200)))
                    ws.send_json({"type": "flush"})
                    time.sleep(0.05)
                    self.assertEqual(recognizer.final_calls, 1)
                    self.assertGreaterEqual(
                        app.state.metrics["asr_offline_busy_fallbacks"], 1
                    )
        finally:
            if old_timeout is None:
                os.environ.pop("ASR_FINALIZATION_TIMEOUT_MS", None)
            else:
                os.environ["ASR_FINALIZATION_TIMEOUT_MS"] = old_timeout

    def test_cumulative_asr_revision_revokes_committed_segment(self):
        class Recognizer:
            def __init__(self):
                self.responses = iter(("北京街道", "上海街道"))

            def create_session(self):
                return ASRSession(self)

            def recognize(self, pcm, cache, is_final):
                return "上海街道" if is_final else next(self.responses)

        old_mode = os.environ.get("ASR_OUTPUT_MODE")
        old_pending = os.environ.get("MAX_PENDING_MS")
        os.environ["ASR_OUTPUT_MODE"] = "cumulative"
        os.environ["MAX_PENDING_MS"] = "20"
        try:
            with patch("app.server.VoiceActivitySegmenter", AlwaysSpeechSegmenter), TestClient(app) as client:
                app.state.asr = Recognizer()
                with client.websocket_connect(
                    "/ws?session_id=cumulative-revision-test"
                ) as ws:
                    ws.receive_json()
                    ws.receive_json()
                    configure_audio(ws)
                    ws.send_bytes(pack_audio_frame(1, 0, bytes(19_200)))
                    for _ in range(30):
                        event = ws.receive_json()
                        if event["type"] == "image":
                            self.assertIn("北京街道", event["prompt"])
                            break
                    else:
                        self.fail("first semantic transaction was not committed")

                    ws.send_bytes(pack_audio_frame(1, 1, bytes(19_200)))
                    ws.send_json({"type": "flush"})
                    saw_revoke_event = False
                    for _ in range(40):
                        event = ws.receive_json()
                        saw_revoke_event |= (
                            event["type"] == "semantic"
                            and event.get("status") == "revoked"
                        )
                        if event["type"] == "image" and "上海街道" in event["prompt"]:
                            self.assertNotIn("北京街道", event["prompt"])
                            self.assertTrue(saw_revoke_event)
                            break
                    else:
                        self.fail("revised semantic transaction was not published")

                    transactions = app.state.sessions[
                        "cumulative-revision-test"
                    ].semantic_ledger.recent()
                    self.assertTrue(any(t["status"] == "revoked" for t in transactions))
                    self.assertTrue(
                        any(
                            t["status"] == "committed" and "上海" in t["text"]
                            for t in transactions
                        )
                    )
        finally:
            if old_mode is None:
                os.environ.pop("ASR_OUTPUT_MODE", None)
            else:
                os.environ["ASR_OUTPUT_MODE"] = old_mode
            if old_pending is None:
                os.environ.pop("MAX_PENDING_MS", None)
            else:
                os.environ["MAX_PENDING_MS"] = old_pending

    def test_reset_during_planning_discards_old_patch(self):
        async def delayed(_planner, state, text):
            await asyncio.sleep(0.03)
            return local_decision(state, text)

        with (
            patch.object(IncrementalPlanner, "plan", delayed),
            TestClient(app) as client,
            client.websocket_connect("/ws") as ws,
        ):
            ws.receive_json()
            ws.receive_json()
            ws.send_json({"type": "text", "value": "北京街道"})
            for _ in range(10):
                if ws.receive_json()["type"] == "planning":
                    break
            ws.send_json({"type": "reset"})
            for _ in range(10):
                if ws.receive_json()["type"] == "reset_done":
                    break
            ws.send_json({"type": "text", "value": "东京街道"})
            for _ in range(20):
                event = ws.receive_json()
                if event["type"] == "image":
                    self.assertIn("东京", event["prompt"])
                    self.assertNotIn("北京", event["prompt"])
                    break
            else:
                self.fail("new scene missing after reset")

    def test_binary_audio_segments_preserve_provenance_and_waiting_clause(self):
        class Recognizer:
            def __init__(self):
                self.responses = iter(
                    [
                        "生成一张北京秋天街道的图像",
                        "嗯路上有老人和小孩嗯",
                        "天空中飞着",
                        "几只白鸽嗯嗯",
                    ]
                )

            def create_session(self):
                return ASRSession(self)

            def recognize(self, pcm, cache, is_final):
                return "" if is_final else next(self.responses)

        with patch("app.server.VoiceActivitySegmenter", AlwaysSpeechSegmenter), TestClient(app) as client:
            app.state.asr = Recognizer()
            with client.websocket_connect("/ws?session_id=binary-beijing-replay") as ws:
                ws.receive_json()
                ws.receive_json()
                configure_audio(ws)
                segments = []
                for index in range(4):
                    ws.send_bytes(pack_audio_frame(1, index, bytes(19_200)))
                    ws.send_json({"type": "flush"})
                    for _ in range(20):
                        event = ws.receive_json()
                        if event["type"] == "transcript" and event.get("segment_id"):
                            segments.append(event["segment_id"])
                        if index == 2 and event["type"] == "noop":
                            self.assertEqual(event["status"], "wait")
                            break
                        if event["type"] == "image":
                            if index == 3:
                                for text in (
                                    "北京",
                                    "秋天",
                                    "老人",
                                    "小孩",
                                    "天空中飞着几只白鸽",
                                ):
                                    self.assertIn(text, event["prompt"])
                                self.assertNotIn("嗯", event["prompt"])
                            break
                    else:
                        self.fail("segment failed to complete")
                self.assertEqual(len(set(segments)), 4)
                session = app.state.sessions["binary-beijing-replay"]
                self.assertIn("嗯", session.transcript)
                self.assertEqual(
                    len(
                        [
                            e
                            for e in session.scene.entities.values()
                            if e["name"] == "白鸽"
                        ]
                    ),
                    1,
                )

    def test_queued_effective_descriptions_are_all_committed(self):
        with (
            TestClient(app) as client,
            client.websocket_connect("/ws?session_id=beijing-replay") as ws,
        ):
            ws.receive_json()
            ws.receive_json()
            for text in (
                "生成一张北京的秋天街道的图像",
                "嗯路上有老人和小孩嗯",
                "天空中飞着",
                "几只白鸽嗯嗯",
            ):
                ws.send_json({"type": "text", "value": text})
            for _ in range(45):
                event = ws.receive_json()
                if event["type"] == "image" and "白鸽" in event["prompt"]:
                    for word in ("北京", "秋天", "老人", "小孩", "几只白鸽"):
                        self.assertIn(word, event["prompt"])
                    self.assertEqual(event["prompt"].count("白鸽"), 1)
                    break
            else:
                self.fail("latest complete scene missing")
            ws.send_json({"type": "diagnostics"})
            for _ in range(10):
                event = ws.receive_json()
                if event["type"] == "diagnostics":
                    self.assertTrue(
                        any(r["stage"] == "scene_accepted" for r in event["records"])
                    )
                    self.assertLessEqual(len(event["records"]), 200)
                    break
            else:
                self.fail("diagnostics missing")

    def test_filler_does_not_cancel_render_or_increment_revision(self):
        os.environ["MOCK_RENDER_STEPS"] = "30"
        os.environ["MOCK_RENDER_STEP_SECONDS"] = "0.003"
        with (
            TestClient(app) as client,
            client.websocket_connect("/ws?session_id=filler-no-cancel") as ws,
        ):
            ws.receive_json()
            ws.receive_json()
            ws.send_json({"type": "text", "value": "生成北京秋天的街道"})
            for _ in range(15):
                if ws.receive_json()["type"] == "working":
                    break
            else:
                self.fail("render not started")
            version = app.state.sessions["filler-no-cancel"].revision
            ws.send_json({"type": "text", "value": "嗯嗯嗯"})
            for _ in range(15):
                event = ws.receive_json()
                self.assertNotEqual(event["type"], "cancelled")
                if event["type"] == "image":
                    self.assertEqual(event["revision"], version)
                    break
            else:
                self.fail("filler prevented image publication")
            self.assertEqual(app.state.sessions["filler-no-cancel"].revision, version)

    def test_noop_completes_and_worker_accepts_next_instruction(self):
        with TestClient(app) as client, client.websocket_connect("/ws") as ws:
            ws.receive_json()
            ws.receive_json()
            ws.send_json({"type": "text", "value": "画一只"})
            for _ in range(8):
                event = ws.receive_json()
                if event["type"] == "noop":
                    self.assertIn("message", event)
                    break
            else:
                self.fail("missing terminal noop event")
            ws.send_json({"type": "text", "value": "猫"})
            for _ in range(15):
                if ws.receive_json()["type"] == "image":
                    break
            else:
                self.fail("planning worker did not process next input")

    def test_v2_uses_one_configured_resolution_per_instruction(self):
        os.environ["MOCK_RENDER_STEPS"] = "2"
        os.environ["MOCK_RENDER_STEP_SECONDS"] = "0.001"
        with (
            TestClient(app) as client,
            client.websocket_connect(
                "/ws?protocol=2&session_id=resolution-test"
            ) as ws,
        ):
            ws.receive_json()
            ws.receive_json()
            ws.send_json({"type": "render_config", "width": 1024, "height": 1024})
            configured = ws.receive_json()
            self.assertEqual(configured["type"], "render_configured")
            self.assertEqual((configured["width"], configured["height"]), (1024, 1024))
            ws.send_json({"type": "text", "value": "画一只猫"})
            frames = []
            for _ in range(20):
                event = ws.receive_json()
                if event["type"] == "image":
                    frames.append(event)
                    break
            self.assertEqual(len(frames), 1)
            self.assertEqual(frames[0]["stage"], "final")
            self.assertEqual(frames[0]["mime_type"], "image/png")
            self.assertEqual((frames[0]["width"], frames[0]["height"]), (1024, 1024))
            self.assertEqual(len(app.state.sessions["resolution-test"].snapshots), 1)

    def test_v2_new_revision_cancels_current_render(self):
        os.environ["MOCK_RENDER_STEPS"] = "20"
        os.environ["MOCK_RENDER_STEP_SECONDS"] = "0.003"
        with (
            TestClient(app) as client,
            client.websocket_connect("/ws?protocol=2") as ws,
        ):
            ws.receive_json()
            ws.receive_json()
            ws.send_json({"type": "text", "value": "画一只猫坐在草地上"})
            for _ in range(20):
                event = ws.receive_json()
                if event["type"] == "working":
                    old_revision = event["revision"]
                    break
            else:
                self.fail("initial render missing")
            ws.send_json({"type": "text", "value": "不对换成雪地"})
            for _ in range(30):
                event = ws.receive_json()
                if event["type"] == "image":
                    self.assertGreater(event["revision"], old_revision)
                    self.assertIn("雪地", event["prompt"])
                    break
            else:
                self.fail("latest final missing")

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
                        self.assertIn("雪地", event["prompt"])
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
                    "audio_protocol": "ddpcm-v1",
                    "stream_epoch": 1,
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
