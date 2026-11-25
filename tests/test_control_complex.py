import unittest

from app.control import SceneController


class ComplexSceneControllerTests(unittest.TestCase):
    def test_multi_object_description_is_not_reduced_to_last_object(self):
        c = SceneController()
        u = c.add_text(
            "在未来城市的广场上，画三个机器人追逐机械狗，旁边有蓝色悬浮汽车和飞船"
        )
        self.assertIsNotNone(u)
        for element in ("三个机器人", "机械狗", "蓝色悬浮汽车", "飞船", "未来城市"):
            self.assertIn(element, u.prompt)

    def test_correction_split_over_asr_chunks(self):
        c = SceneController()
        self.assertIsNotNone(c.add_text("画一只猫坐在草地上"))
        self.assertIsNone(c.add_text("不对换成"))
        correction = c.add_text("雪地")
        self.assertEqual(correction.operation, "edit")
        self.assertIn("雪地", correction.prompt)
        self.assertNotIn("草地", correction.prompt)
        update = c.add_text("天空改成粉色")
        self.assertIn("粉色天空", update.prompt)
        self.assertIn("雪地", update.prompt)

    def test_object_color_correction(self):
        c = SceneController()
        self.assertIsNotNone(c.add_text("画一辆红色汽车在森林里"))
        update = c.add_text("把红色汽车改成蓝色")
        self.assertIn("蓝色汽车", update.prompt)
        self.assertNotIn("红色汽车", update.prompt)
        self.assertIn("森林", update.prompt)

    def test_unseen_words_preserved(self):
        c = SceneController()
        update = c.add_text("蒸汽朋克风格的量子实验室，五名科学家正在研究水晶引擎")
        self.assertIn("量子实验室", update.prompt)
        self.assertIn("五名科学家", update.prompt)
        self.assertIn("水晶引擎", update.prompt)

    def test_targetless_complete_replacement_replaces_whole_scene(self):
        controller = SceneController()
        controller.add_text("画一只白色兔子在森林里")
        update = controller.add_text("改成一只黑色兔子在雪地里")
        self.assertIn("一只黑色兔子在雪地里", update.prompt)
        self.assertNotIn("白色兔子", update.prompt)
        self.assertNotIn("森林", update.prompt)


if __name__ == "__main__":
    unittest.main()
