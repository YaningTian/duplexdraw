import os
import threading
import time
import unittest

os.environ["MOCK_MODE"] = "1"
os.environ["MOCK_RENDER_STEPS"] = "20"
os.environ["MOCK_RENDER_STEP_SECONDS"] = "0.005"

from app.engines import ImageRenderer, RenderCancelled, TranscriptNormalizer


class EngineV2Tests(unittest.TestCase):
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
