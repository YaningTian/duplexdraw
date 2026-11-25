import unittest

from app.control import SceneController


class TestSceneController(unittest.TestCase):
    def test_incremental_and_revision(self):
        c = SceneController()
        first = c.add_text("画一只猫")
        self.assertEqual(first.revision, 1)
        self.assertIn("cat", first.prompt)
        second = c.add_text("坐在草地上")
        self.assertEqual(second.operation, "edit")
        self.assertIn("grassy", second.prompt)
        c.add_text("不对换成")
        third = c.add_text("雪地")
        self.assertIn("snowy", third.prompt)
        self.assertNotIn("grassy", third.prompt)

    def test_avoid_incomplete(self):
        c = SceneController()
        self.assertIsNone(c.add_text("画一只"))
        self.assertIsNotNone(c.add_text("猫"))

    def test_color_sky(self):
        c = SceneController()
        c.add_text("画一只猫坐在雪地上")
        r = c.add_text("天空改成粉色")
        self.assertIn("pink sky", r.prompt)


if __name__ == "__main__":
    unittest.main()
