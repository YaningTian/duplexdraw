import os
import threading
import time
import unittest
from unittest.mock import patch

os.environ["MOCK_MODE"] = "1"
os.environ["MOCK_RENDER_STEPS"] = "20"
os.environ["MOCK_RENDER_STEP_SECONDS"] = "0.005"

from app.engines import (
    CHUNK_SAMPLES,
    ASRSession,
    FinalASRHypothesis,
    ImageRenderer,
    RenderCancelled,
    StreamingASR,
    TranscriptNormalizer,
)


class EngineV2Tests(unittest.TestCase):
    def test_backend_capabilities_and_language_routing_are_explicit(self):
        asr = StreamingASR.__new__(StreamingASR)
        asr.final_model = object()
        asr.sensevoice_model = object()
        asr.final_backend = "auto"
        capabilities = asr.public_capabilities()
        self.assertEqual(capabilities["paraformer"]["languages"], ["zh"])
        self.assertFalse(capabilities["sensevoice"]["hotwords"])
        expected = FinalASRHypothesis("hello", language="en", backend="sensevoice")
        with patch.object(asr, "_recognize_sensevoice", return_value=expected) as call:
            self.assertEqual(asr.recognize_final(b"\0\0", "en"), expected)
        call.assert_called_once_with(b"\0\0", "en")

    def test_exact_chunk_finalizes_cache_with_empty_input(self):
        class Recognizer:
            def __init__(self):
                self.calls = []

            def recognize(self, pcm, cache, is_final):
                self.calls.append((len(pcm), is_final))
                cache["seen"] = True
                return "白鸽" if not is_final else "飞着"

        recognizer = Recognizer()
        session = ASRSession(recognizer)
        first = session.feed(bytes(CHUNK_SAMPLES * 2))[0]
        final = session.flush()[0]
        self.assertEqual(recognizer.calls, [(CHUNK_SAMPLES * 2, False), (0, True)])
        self.assertEqual(first.segment_id, final.segment_id)
        self.assertGreater(final.sequence, first.sequence)
        self.assertTrue(final.is_final)
        self.assertEqual(final.end_sample, CHUNK_SAMPLES)
        self.assertEqual(session.cache, {})
        self.assertEqual(session.flush(), [])

    def test_default_delta_does_not_remove_real_repeated_words(self):
        class Recognizer:
            def recognize(self, pcm, cache, is_final):
                return "白鸽" if not is_final else ""

        session = ASRSession(Recognizer())
        results = session.feed(bytes(CHUNK_SAMPLES * 4))
        self.assertEqual([r.text for r in results], ["白鸽", "白鸽"])

    def test_cumulative_hypotheses_are_deduplicated(self):
        normalizer = TranscriptNormalizer("auto")
        self.assertEqual(normalizer.push("画一只猫"), "画一只猫")
        self.assertEqual(normalizer.push("画一只猫坐在"), "坐在")
        self.assertEqual(normalizer.push("画一只猫坐在草地上"), "草地上")
        self.assertEqual(normalizer.push("画一只猫坐在草地上"), "")

    def test_delta_chunks_are_preserved(self):
        normalizer = TranscriptNormalizer("auto")
        self.assertEqual(normalizer.push("画一只猫"), "画一只猫")
        self.assertEqual(normalizer.push("坐在草地上"), "坐在草地上")

    def test_stable_prefix_and_offline_revision_metadata(self):
        normalizer = TranscriptNormalizer("cumulative")
        normalizer.push("天空中飞着白个")
        normalizer.push("天空中飞着白鸽")
        self.assertGreaterEqual(normalizer.stable_prefix_length, 6)

        class Recognizer:
            def recognize(self, pcm, cache, is_final):
                return "白个" if not is_final else ""

        session = ASRSession(Recognizer())
        session.feed(bytes(CHUNK_SAMPLES * 2))
        final = session.flush()[0]
        revised = session.revise_final(
            final,
            FinalASRHypothesis("白鸽。", 0.91, ((0, 400),)),
        )
        self.assertEqual(revised.segment_id, final.segment_id)
        self.assertEqual(revised.pass_type, "offline")
        self.assertEqual(revised.confidence, 0.91)
        self.assertTrue(revised.revised)

    def test_offline_timestamp_falls_back_to_sentence_boundaries(self):
        self.assertEqual(
            StreamingASR._result_timestamps(
                {
                    "sentence_info": [
                        {"start": 10, "end": 420, "text": "第一句。"},
                        {"start": 430, "end": 900, "text": "第二句。"},
                    ]
                }
            ),
            ((10, 420), (430, 900)),
        )

    def test_mock_render_is_cancellable(self):
        os.environ["MOCK_RENDER_STEPS"] = "30"
        os.environ["MOCK_RENDER_STEP_SECONDS"] = "0.005"
        renderer = ImageRenderer()
        token = threading.Event()
        outcome = []

        def run():
            try:
                renderer.render("cat", cancel_event=token)
            except RenderCancelled as exc:
                outcome.append(exc)

        thread = threading.Thread(target=run)
        thread.start()
        time.sleep(0.02)
        token.set()
        thread.join(timeout=1)
        self.assertFalse(thread.is_alive())
        self.assertIsInstance(outcome[0], RenderCancelled)


if __name__ == "__main__":
    unittest.main()
