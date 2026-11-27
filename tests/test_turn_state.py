import asyncio
import unittest
from unittest.mock import patch

from app.turn_state import RuleTurnStateProvider, TurnStateRouter


class TurnStateTests(unittest.TestCase):
    def test_rule_states_are_general_not_case_specific(self):
        provider = RuleTurnStateProvider()
        self.assertEqual(asyncio.run(provider.classify("嗯")).state, "backchannel")
        self.assertEqual(
            asyncio.run(provider.classify("把天空改成")).state, "incomplete"
        )
        self.assertEqual(
            asyncio.run(provider.classify("增加三只海鸥")).state, "complete"
        )

    def test_remote_failure_falls_back_and_opens_circuit(self):
        router = TurnStateRouter("http://127.0.0.1:1/classify", 50)
        with patch.object(router, "_remote", side_effect=OSError("offline")):
            for _ in range(3):
                result = asyncio.run(router.classify("画一只猫"))
        self.assertEqual(result.state, "complete")
        self.assertEqual(result.source, "rules")
        self.assertGreater(router.disabled_until, 0)


if __name__ == "__main__":
    unittest.main()
