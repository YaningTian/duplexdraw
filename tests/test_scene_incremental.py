import asyncio
import unittest

from app.incremental import IncrementalPlanner
from app.scene import SceneOperation, SceneState, clean_speech, local_decision


class SceneTests(unittest.TestCase):
    def test_same_beijing_input_without_punctuation(self):
        text = "生成北京秋天街道的图像路上有老人和小孩天空中飞着几只白鸽"
        state = SceneState().apply(local_decision(SceneState(), text).operations)
        self.assertEqual(state.entities["老人"]["location"], "路上")
        self.assertEqual(state.entities["白鸽"]["location"], "天空中")
        self.assertEqual(state.compile().count("白鸽"), 1)

    def test_beijing_replay_retains_people_and_updates_pigeons(self):
        state = SceneState()
        for text in (
            "生成一张北京的秋天街道的图像",
            "嗯路上有老人和小孩嗯嗯",
            "天空中飞着白鸽嗯",
            "天空中飞着几只白鸽嗯",
        ):
            decision = local_decision(state, text)
            state = state.apply(decision.operations)
        prompt = state.compile()
        for value in ("北京", "秋天", "街道", "老人", "小孩", "天空中飞着几只白鸽"):
            self.assertIn(value, prompt)
        self.assertEqual(prompt.count("白鸽"), 1)
        self.assertNotIn("嗯", prompt)
        self.assertNotIn("Visual keywords", prompt)
        before = state.to_dict()
        for text in ("嗯嗯嗯嗯", "天空中飞着几只白鸽"):
            state = state.apply(local_decision(state, text).operations)
        self.assertEqual(state.to_dict(), before)

    def test_cleaning_keeps_negation_pronouns_unknown_objects(self):
        self.assertIn("New York", clean_speech("嗯New York的街道嗯"))
        text = "嗯不要删除那个穿红衣服的人，旁边有量子水晶引擎呃"
        cleaned = clean_speech(text)
        self.assertIn("不要删除那个穿红衣服的人", cleaned)
        state = SceneState().apply(local_decision(SceneState(), cleaned).operations)
        self.assertIn("量子水晶引擎", state.compile())
        self.assertIn("不要", state.compile())

    def test_cleaning_preserves_embedded_hesitation_characters(self):
        self.assertEqual(clean_speech("阿呃尔法"), "阿呃尔法")
        self.assertEqual(clean_speech("嗯帮我画一只猫嗯"), "帮我画一只猫")
        self.assertEqual(clean_speech("嗯嗯嗯"), "")

    def test_incomplete_clause_waits_and_can_be_completed(self):
        state = SceneState()
        decision = local_decision(state, "天空中飞着嗯")
        self.assertEqual(decision.status, "wait")
        completed = local_decision(state, decision.pending + "几只白鸽")
        self.assertIn("天空中飞着几只白鸽", state.apply(completed.operations).compile())

    def test_spoken_incomplete_structures_wait(self):
        for text in (
            "画一个穿着",
            "让它站在",
            "背景里有",
            "然后再",
            "我想改一下",
            "画一只“白色的猫",
        ):
            self.assertEqual(local_decision(SceneState(), text).status, "wait", text)

    def test_explicit_addition_creates_another_group(self):
        state = SceneState()
        for text in ("天空中飞着几只白鸽", "再加三只白鸽"):
            state = state.apply(local_decision(state, text).operations)
        self.assertEqual(len(state.entities), 2)

    def test_do_not_delete_is_not_a_delete_request(self):
        state = SceneState(entities={"白鸽": {"name": "白鸽"}})
        decision = local_decision(state, "不要删除白鸽")
        self.assertIn("白鸽", state.apply(decision.operations).entities)

    def test_patch_is_transactional_on_validation_failure(self):
        state = SceneState()
        with self.assertRaises(ValueError):
            state.apply(
                (SceneOperation("constraint", value="北京"), SceneOperation("broken"))
            )
        self.assertEqual(state.to_dict(), SceneState().to_dict())

    def test_style_edit_removes_conflicting_realism(self):
        state = SceneState(constraints=["东京雨夜，写实摄影质感，有撑着伞的路人"])
        state = state.apply(
            local_decision(state, "嗯，改成动漫版本的改成动漫版本的").operations
        )
        prompt = state.compile()
        self.assertIn("东京雨夜", prompt)
        self.assertIn("撑着伞", prompt)
        self.assertIn("日式动漫风格", prompt)
        self.assertNotIn("写实", prompt)
        self.assertNotIn("摄影质感", prompt)


class IncrementalPlannerTests(unittest.IsolatedAsyncioTestCase):
    def planner(self):
        planner = IncrementalPlanner()
        planner.base_url, planner.api_key, planner.model = (
            "https://example.invalid/v1",
            "test",
            "test",
        )
        return planner

    async def test_cloud_omission_cannot_drop_recognized_pigeons(self):
        planner = self.planner()

        async def response(*_):
            return {"status": "noop", "operations": [], "pending": ""}

        planner.request = response
        state = SceneState(constraints=["北京秋天的街道"])
        decision = await planner.plan(state, "天空中飞着几只白鸽")
        self.assertEqual(decision.status, "apply")
        self.assertIn("几只白鸽", state.apply(decision.operations).compile())
        self.assertEqual(state.version, 0)

    async def test_cloud_alias_does_not_duplicate_local_entity(self):
        planner = self.planner()

        async def response(*_):
            return {
                "status": "apply",
                "operations": [
                    {
                        "op": "upsert",
                        "target": "bird1",
                        "field": "name",
                        "value": "白鸽",
                    }
                ],
                "pending": "",
            }

        planner.request = response
        decision = await planner.plan(SceneState(), "天空中飞着几只白鸽")
        result = SceneState().apply(decision.operations)
        self.assertEqual(len(result.entities), 1)
        self.assertIn("几只白鸽", result.compile())

    async def test_timeout_preserves_unseen_user_constraint(self):
        planner = self.planner()
        planner.timeout = 0.01

        async def slow(*_):
            await asyncio.sleep(1)

        planner.request = slow
        decision = await planner.plan(SceneState(), "五名科学家研究量子引擎")
        self.assertIn("量子引擎", SceneState().apply(decision.operations).compile())
        self.assertIn("Timeout", decision.warning)

    def test_invalid_or_unrequested_operations_are_rejected(self):
        state = SceneState(entities={"bird": {"name": "白鸽"}})
        for raw in (
            {
                "status": "apply",
                "operations": [
                    {"op": "remove", "target": "bird", "field": "", "value": ""}
                ],
                "pending": "",
            },
            {
                "status": "apply",
                "operations": [
                    {
                        "op": "upsert",
                        "target": "new",
                        "field": "name",
                        "value": "自行车",
                    }
                ],
                "pending": "",
            },
            {"status": "reset", "operations": [], "pending": ""},
        ):
            with self.assertRaises(ValueError):
                IncrementalPlanner.validate(state, "天空中有白鸽", raw)


if __name__ == "__main__":
    unittest.main()
