import os
import unittest

from app.engines import CHUNK_SAMPLES, ASRSession, TranscriptNormalizer
from app.scene import SceneOperation, SceneState
from app.semantics import CommitPolicy, SemanticLedger, operation_signature


class CommitPolicyTests(unittest.TestCase):
    def test_incomplete_clause_stays_candidate_at_acoustic_boundaries(self):
        self.assertEqual(
            CommitPolicy.should_plan("天空中飞着", "max_wait"),
            (False, "incomplete_clause"),
        )
        self.assertEqual(
            CommitPolicy.should_plan("天空中飞着", "silence"),
            (False, "incomplete_clause"),
        )
        self.assertEqual(
            CommitPolicy.should_plan("把汽车改成", "final"),
            (False, "incomplete_clause"),
        )

    def test_complete_clause_can_commit_during_continuous_speech(self):
        self.assertEqual(
            CommitPolicy.should_plan("画一只猫坐在草地上", "max_wait"),
            (True, "complete_clause_timeout"),
        )


class SemanticLedgerTests(unittest.TestCase):
    def test_operation_signature_is_order_independent_and_tracks_stability(self):
        left = (
            SceneOperation("upsert", "白鸽", "name", "白鸽"),
            SceneOperation("upsert", "白鸽", "count", "几只"),
        )
        right = tuple(reversed(left))
        self.assertEqual(operation_signature(left), operation_signature(right))

        ledger = SemanticLedger()
        first = ledger.new_candidate(SceneState(), "天空中飞着几只白鸽", asr_revision=1)
        same = ledger.new_candidate(
            SceneState(),
            "天空中飞着几只白鸽嗯",
            asr_revision=2,
            transaction_id=first.transaction_id,
        )
        self.assertEqual(same.operation_signature, first.operation_signature)
        self.assertEqual(same.stable_revision_count, 2)
        self.assertEqual(same.unresolved_slots, ())

    def test_asr_revision_revokes_old_semantics_and_keeps_other_segments(self):
        ledger = SemanticLedger()
        state = SceneState()

        first = ledger.new_candidate(state, "北京街道", ("seg-1",), 1)
        first_ops = (SceneOperation("constraint", value="北京街道"),)
        after_first = state.apply(first_ops)
        ledger.commit(first.transaction_id, first_ops, "test", state, after_first)

        second = ledger.new_candidate(after_first, "路上有老人", ("seg-2",), 1)
        second_ops = (
            SceneOperation("upsert", "老人", "name", "老人"),
            SceneOperation("upsert", "老人", "location", "路上"),
        )
        after_second = after_first.apply(second_ops)
        ledger.commit(
            second.transaction_id,
            second_ops,
            "test",
            after_first,
            after_second,
        )

        replacement = ledger.new_candidate(
            after_second, "上海街道", ("seg-1",), 2
        )
        base, revoked = ledger.preview_revoke(("seg-1",))
        self.assertNotIn("北京", base.compile())
        self.assertIn("老人", base.compile())
        ledger.revoke(revoked)
        replacement_ops = (SceneOperation("constraint", value="上海街道"),)
        final = base.apply(replacement_ops)
        ledger.commit(
            replacement.transaction_id,
            replacement_ops,
            "test",
            base,
            final,
        )

        rebuilt = ledger.rebuild()
        self.assertIn("上海街道", rebuilt.compile())
        self.assertIn("老人", rebuilt.compile())
        self.assertNotIn("北京街道", rebuilt.compile())
        self.assertEqual(ledger.find(first.transaction_id).status, "revoked")

    def test_rebase_prevents_undone_transactions_from_reappearing(self):
        restored = SceneState(constraints=["正式快照"])
        ledger = SemanticLedger()
        ledger.rebase(restored)
        self.assertEqual(ledger.rebuild().compile(), "正式快照")
        self.assertEqual(ledger.recent(), [])


class ASRRevisionTests(unittest.TestCase):
    def test_cumulative_normalizer_exposes_replacement(self):
        normalizer = TranscriptNormalizer("cumulative")
        self.assertEqual(normalizer.push("天空中飞着白个"), "天空中飞着白个")
        self.assertFalse(normalizer.revised)
        self.assertEqual(normalizer.push("天空中飞着白鸽"), "天空中飞着白鸽")
        self.assertTrue(normalizer.revised)
        self.assertEqual(normalizer.hypothesis, "天空中飞着白鸽")

    def test_asr_event_carries_hypothesis_revision_and_revised_flag(self):
        class Recognizer:
            def __init__(self):
                self.values = iter(("天空中飞着白个", "天空中飞着白鸽"))

            def recognize(self, pcm, cache, is_final):
                return next(self.values)

        previous = os.environ.get("ASR_OUTPUT_MODE")
        os.environ["ASR_OUTPUT_MODE"] = "cumulative"
        try:
            session = ASRSession(Recognizer())
            first = session.feed(bytes(CHUNK_SAMPLES * 2))[0]
            second = session.flush()[0]
        finally:
            if previous is None:
                os.environ.pop("ASR_OUTPUT_MODE", None)
            else:
                os.environ["ASR_OUTPUT_MODE"] = previous
        self.assertEqual(first.revision, 1)
        self.assertEqual(second.revision, 2)
        self.assertTrue(second.revised)
        self.assertEqual(second.hypothesis, "天空中飞着白鸽")


if __name__ == "__main__":
    unittest.main()
