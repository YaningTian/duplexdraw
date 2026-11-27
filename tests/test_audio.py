import struct
import unittest

from app.audio import (
    FRAME_BYTES,
    AudioQualityTracker,
    AudioResampler,
    VoiceActivitySegmenter,
)


class FakeVAD:
    def is_speech(self, frame, sample_rate):
        del sample_rate
        return frame[0] == 1


class AudioTests(unittest.TestCase):
    def test_streaming_resampler_drains_tail_on_empty_final(self):
        resampler = AudioResampler(48_000)
        first = resampler.process(bytes(4_800 * 2))
        tail = resampler.process(b"", final=True)
        self.assertEqual(len(first) + len(tail), 3_200)

    def test_48k_audio_is_resampled_to_16k(self):
        source = bytes(4_800 * 2)  # 100ms mono s16le
        output = AudioResampler(48_000).process(source, final=True)
        self.assertLessEqual(abs(len(output) - 3_200), 4)

    def test_vad_start_and_silence_end(self):
        segmenter = VoiceActivitySegmenter(end_ms=60, start_frames=2, vad=FakeVAD())
        voiced = bytes([1]) + bytes(FRAME_BYTES - 1)
        silence = bytes(FRAME_BYTES)
        self.assertEqual(segmenter.feed(voiced), [])
        self.assertEqual(segmenter.feed(voiced)[0].kind, "speech_start")
        self.assertEqual(segmenter.feed(silence + silence), [])
        self.assertEqual(segmenter.feed(silence)[0].kind, "speech_end")

    def test_force_end_only_when_active(self):
        segmenter = VoiceActivitySegmenter(end_ms=100, start_frames=1, vad=FakeVAD())
        voiced = bytes([1]) + bytes(FRAME_BYTES - 1)
        segmenter.feed(voiced)
        self.assertEqual(segmenter.force_end()[0].kind, "speech_end")
        self.assertEqual(segmenter.force_end(), [])

    def test_audio_quality_detects_quiet_and_clipped_input(self):
        tracker = AudioQualityTracker()
        tracker.add(struct.pack("<100h", *([10] * 100)))
        self.assertEqual(tracker.snapshot()["quality"], "too_quiet")
        tracker.reset()
        tracker.add(struct.pack("<100h", *([32767] * 100)))
        self.assertEqual(tracker.snapshot()["quality"], "clipped")


if __name__ == "__main__":
    unittest.main()
