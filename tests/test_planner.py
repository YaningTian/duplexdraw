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
    async def test_spoken_anime_edit_preserves_scene_and_removes_realism(self):
        planner = HybridScenePlanner()
        scene = "雨后深夜的东京街头，写实电影感风格：有撑着伞的路人，孤独又浪漫，写实摄影质感"
        plan, warning = await planner.plan(
            scene, [], "嗯，改成动漫版本的改成动漫版本的", 8
        )
        self.assertEqual(plan.operation, "edit")
        self.assertEqual(plan.source, "local_fast")
        self.assertIsNone(warning)
        for text in ("东京街头", "撑着伞", "孤独又浪漫", "日式动漫风格"):
            self.assertIn(text, plan.prompt)
        self.assertNotIn("写实", plan.prompt)
        self.assertNotIn("摄影质感", plan.prompt)
        repeated, _ = await planner.plan(plan.prompt, [], "改成动漫版本的", 9)
        self.assertEqual(repeated.operation, "noop")

    async def test_cloud_has_total_deadline_and_local_fallback(self):
        import asyncio

        planner = HybridScenePlanner()
        planner.cloud.timeout = 0.01

        async def slow(*_args):
            await asyncio.sleep(1)

        planner.cloud.plan = slow
        plan, warning = await planner.plan("", [], "画一只猫", 1)
        self.assertEqual(plan.source, "local_fallback")
        self.assertIn("timeout", warning)

    async def test_explicit_controls_skip_cloud(self):
        planner = HybridScenePlanner()

        async def forbidden(*_args):
            self.fail("explicit controls should not call cloud")

        planner.cloud.plan = forbidden
        plan, warning = await planner.plan("一只猫", [], "撤销上一步", 2)
        self.assertEqual(plan.operation, "undo")
        self.assertIsNone(warning)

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
