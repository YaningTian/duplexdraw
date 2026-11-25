import os
import unittest

for key in ("SCENE_LLM_BASE_URL", "SCENE_LLM_API_KEY", "SCENE_LLM_MODEL"):
    os.environ.pop(key, None)

from app.planner import (
    HybridScenePlanner,
    OpenAICompatiblePlanner,
    PlannerError,
    ScenePlan,
)


class PlannerTests(unittest.IsolatedAsyncioTestCase):
    async def test_unconfigured_cloud_falls_back_locally(self):
        planner = HybridScenePlanner()
        plan, warning = await planner.plan("", [], "画一只猫", 1)
        self.assertEqual(plan.source, "local_fallback")
        self.assertIn("猫", plan.prompt)
        self.assertIn("not configured", warning)

    def test_rejects_invalid_cloud_operation(self):
        with self.assertRaises(PlannerError):
            OpenAICompatiblePlanner._validate(
                {
                    "operation": "delete",
                    "prompt": "x",
                    "edit_instruction": "",
                    "preserve": [],
                },
                "",
                "",
                1,
            )

    def test_valid_cloud_plan(self):
        plan = OpenAICompatiblePlanner._validate(
            {
                "operation": "edit",
                "prompt": "雪地上的猫",
                "edit_instruction": "换成雪地",
                "preserve": ["猫"],
            },
            "草地上的猫",
            "换成雪地",
            2,
        )
        self.assertEqual(plan.source, "llm")
        self.assertIn("必须保持不变", plan.render_prompt)

    async def test_cloud_success_synchronizes_local_fallback(self):
        planner = HybridScenePlanner()

        async def cloud_plan(*_args):
            return ScenePlan(
                revision=1,
                operation="generate",
                prompt="一艘飞船停在月球表面",
                edit_instruction="",
                source="llm",
            )

        planner.cloud.plan = cloud_plan
        accepted, warning = await planner.plan("", [], "画一只猫", 1)
        self.assertEqual(accepted.source, "llm")
        self.assertIsNone(warning)

        # Simulate a later cloud outage: fallback must start from the cloud scene,
        # not from the original local "cat" plan.
        async def unavailable(*_args):
            raise PlannerError("simulated outage")

        planner.cloud.plan = unavailable
        fallback, _ = await planner.plan(
            accepted.prompt, [accepted.prompt], "把天空改成粉色", 2
        )
        self.assertIn("飞船", fallback.prompt)
        self.assertNotIn("画一只猫", fallback.prompt)


if __name__ == "__main__":
    unittest.main()
