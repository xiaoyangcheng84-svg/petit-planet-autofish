"""直做模式自动做菜测试。验证无需图寻菜谱即可直接制作当前打开的菜品，并保留所有安全护栏。"""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from petit_fish.core.config import get_project_root
from petit_fish.core.types import Frame, RecognitionResult
from petit_fish.cooking import CookTask, CookConfig
from petit_fish.cooking.vision import (detect_cook_state, extra_signals, load_ui_templates, reward_kind)
from petit_fish.platform.input_ctrl import MockInputController


def put(image, tpl, x, y):
    h, w = tpl.shape[:2]
    image[y:y+h, x:x+w] = tpl


def scaled(image, size=(1280, 800)):
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def kitchen():
    ui = load_ui_templates()
    menu = np.full((1598, 2558, 3), (140, 170, 194), np.uint8)
    # 故意不放任何菜品卡片模板，验证直做模式不依赖图寻或金框选中。
    put(menu, ui["cook_start_btn"], 2135, 1450)
    put(menu, ui["cook_max_btn"], 1955, 1300)
    menu[1464:1518, 1600:1955] = (0, 202, 230)
    skip = np.full_like(menu, 68)
    put(skip, ui["cook_esc_skip"], 2240, 55)
    reward = np.full_like(menu, (29, 44, 57))
    put(reward, ui["reward_banner"], 1163, 402)
    extra = np.full_like(menu, 32)
    extra[415:963, 824:1680] = (48, 212, 236)
    return ui, menu, skip, reward, extra


class CookingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ui, *images = kitchen()
        cls.originals = images
        cls.menu, cls.skip, cls.reward, cls.extra = [Frame(scaled(i)) for i in images]

    def setUp(self):
        self.folder = TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.ctx = MagicMock()
        self.ctx.project_root = get_project_root()
        self.ctx.archiver.log_dir = Path(self.folder.name)
        self.ctx.engine = SimpleNamespace(is_paused=False, _pause_serial=0, pause=MagicMock())
        self.ctx.input = MockInputController()
        self.ctx.focus_guard = None
        self.ctx.is_stopped.return_value = False
        self.ctx.wait_interruptible.return_value = True
        self.ctx.ocr.recognize.side_effect = self.read_text
        self.now = 100.
        timer = patch("petit_fish.cooking.task.time.monotonic", side_effect=lambda: self.now)
        timer.start()
        self.addCleanup(timer.stop)
        self.task = CookTask(self.ctx, CookConfig())

    def read_text(self, frame, words):
        texts = ["大成功", "点击屏幕继续"] if frame.image[0, 0, 0] == 32 else ["获得物品"]
        return RecognitionResult(True, detail={"matched_texts": texts})

    def step(self, frame, second=None):
        self.now += 1.1
        self.ctx.grab_frame.return_value = second if second is not None else frame
        return self.task.step_frame(frame)

    def clicks(self):
        return [(data["x"], data["y"]) for _, op, data in self.ctx.input.events if op == "mouse_down"]

    def fast_pages(self):
        perfect = np.full_like(self.originals[3], 45)
        put(perfect, self.ui["perfect_title"], 82, 64)
        perfect[245:296, 90:495] = (55, 219, 251)
        items = self.originals[2].copy()
        put(items, self.ui["reward_next"], 1178, 1458)
        return Frame(scaled(perfect)), Frame(scaled(items))

    def test_unlimited_fast_loop_without_dish_template_or_ocr(self):
        self.task = CookTask(self.ctx, CookConfig(target_batches=0))
        perfect, items = self.fast_pages()
        self.ctx.ocr.recognize.side_effect = AssertionError("常见结算不需要 OCR")
        self.assertTrue(self.step(self.menu))
        for i in range(12):
            self.step(self.skip)
            self.task._next_ocr = self.now + 10
            if i % 3 == 1:
                self.step(perfect)
            self.step(items)
            self.assertTrue(self.step(self.menu))
            self.assertEqual(self.task.completed_batches, i+1)
        self.assertEqual(self.task.high_grade_batches, 4)
        self.assertEqual(len(self.clicks()), 13+12+4)
        self.assertEqual([d["key"] for _, op, d in self.ctx.input.events if op == "key_down"], ["esc"]*12)
        self.assertFalse(any(op == "wheel_client" for _, op, _ in self.ctx.input.events))

    def test_flash_then_menu_counts_once_without_clicking_menu_as_reward(self):
        self.task = CookTask(self.ctx, CookConfig(target_batches=0))
        _, items = self.fast_pages()
        self.step(self.menu)
        self.step(self.skip)
        self.step(items, self.menu)
        self.assertEqual(len(self.clicks()), 1)
        self.assertTrue(self.step(self.menu))
        self.assertEqual(self.task.completed_batches, 1)
        self.assertEqual(self.clicks()[0], self.clicks()[1])
        self.now += 4
        self.assertFalse(self.step(self.menu))
        self.assertEqual(self.task.completed_batches, 1)

    def test_skip_and_level_can_recover_missed_items_but_no_blind_restart(self):
        self.task = CookTask(self.ctx, CookConfig(target_batches=0, auto_skip_cutscene=False))
        image = np.full_like(self.originals[3], 40)
        icon = self.ui["cook_level"]
        put(image, (icon * np.array([.25, .89, 1.])).astype(np.uint8), 84, 1380)
        level = Frame(scaled(image))
        self.step(self.menu)
        self.step(self.skip)
        self.step(level)
        self.step(level)
        self.assertTrue(self.step(self.menu))
        self.assertEqual(self.task.completed_batches, 1)
        self.assertFalse(any(op == "key_down" for _, op, _ in self.ctx.input.events))
        self.assertEqual(self.clicks()[1:3], [(972, 624)] * 2)
        self.step(level)
        self.step(level)
        self.assertFalse(self.step(self.menu))
        self.assertEqual(len(self.clicks()), 4)

    def test_verified_retry_cadence_and_gold_name_required(self):
        perfect, items = self.fast_pages()
        self.step(perfect)
        self.step(items)
        self.assertEqual(self.clicks(), [])
        self.step(self.menu)
        incomplete = perfect.image.copy()
        incomplete[100:] = 45
        self.step(Frame(incomplete))
        self.assertEqual(len(self.clicks()), 1)
        self.ctx.grab_frame.return_value = items
        for i in range(9):
            self.now += .05
            self.task.step_frame(items)
            self.assertEqual(len(self.clicks()), 2 + i//4)
        self.assertEqual(self.task.completed_batches, 1)
        self.ctx.ocr.recognize.assert_not_called()

    def test_feast_retries_without_ocr_and_changes_page_immediately(self):
        image = np.full_like(self.originals[3], 60)
        for y, x, color in [(75, 180, (222, 248, 250)), (170, 90, (222, 248, 250)),
                            (245, 90, (55, 219, 251))]:
            for col in range(x, 645, 20):
                image[y:y+42, col:col+10] = color
        feast = Frame(scaled(image))
        self.assertEqual(detect_cook_state(feast.image, self.ui).state, "PERFECT")
        _, items = self.fast_pages()
        self.step(self.menu)
        self.task._next_ocr = self.now + 30
        self.step(feast)
        self.step(feast)
        self.step(feast)
        self.ctx.grab_frame.return_value = items
        self.task.step_frame(items)
        self.assertEqual(self.clicks()[1:], [(972, 624)] * 4)
        self.assertEqual((self.task.completed_batches, self.task.high_grade_batches), (1, 1))
        self.step(feast, self.menu)
        self.assertFalse(self.step(self.menu))
        self.assertEqual(len(self.clicks()), 5)
        self.ctx.ocr.recognize.assert_not_called()

    def test_menu_and_skip_multiscale(self):
        for size in ((2558, 1598), (1920, 1200), (1280, 800), (576, 360)):
            menu, skip, reward, extra = [scaled(i, size) for i in self.originals]
            st = detect_cook_state(menu, self.ui)
            self.assertEqual(st.state, "MENU")
            self.assertTrue(st.start_btn_enabled)
            self.assertGreater(st.slider_fill_ratio, .82)
            self.assertEqual(detect_cook_state(skip, self.ui).state, "CUTSCENE_SKIP")
            self.assertEqual(detect_cook_state(reward, self.ui).state, "REWARD")
            self.assertEqual(detect_cook_state(extra, self.ui).state, "COOK_ANIM")
            self.assertTrue(extra_signals(extra, None)[0])

    def test_double_result_sequences_and_stale_frames(self):
        for order in ("HR", "RH", "H", "R"):
            with self.subTest(order=order):
                self.task = CookTask(self.ctx, CookConfig())
                self.ctx.input.events.clear()
                self.assertTrue(self.step(self.menu))
                self.assertTrue(self.step(self.skip))
                self.assertIn("key_down", [name for _, name, _ in self.ctx.input.events])
                for page in order:
                    frame = self.extra if page == "H" else self.reward
                    self.assertTrue(self.step(frame))
                    self.assertTrue(self.step(frame))
                self.assertFalse(self.step(self.menu))
                self.assertEqual(self.clicks()[1:], [(972, 624)] * len(order))
                self.assertEqual(self.task.completed_batches, 1)
                self.assertEqual(self.task.high_grade_batches, int("H" in order))

    def test_blocked_input_does_not_start_or_count(self):
        with patch.object(self.ctx.input, "click", return_value=False):
            self.assertTrue(self.step(self.menu))
            self.assertFalse(self.task._cycle)
        self.assertTrue(self.step(self.menu))
        with patch.object(self.ctx.input, "click", return_value=False):
            self.assertTrue(self.step(self.extra))
            self.assertEqual(self.task.completed_batches, 0)
            self.assertFalse(self.task._claimed)
        self.assertTrue(self.step(self.extra))
        self.assertEqual(self.task.high_grade_batches, 1)
        with patch.object(self.ctx.input, "mouse_down"), patch.object(self.ctx.input, "move_client") as move:
            self.assertFalse(self.task._drag(100, 200, 100))
            move.assert_not_called()

    def test_multi_batch_counts_reset_only_after_menu(self):
        self.task = CookTask(self.ctx, CookConfig(target_batches=2))
        self.step(self.menu)
        self.step(self.reward)
        self.assertTrue(self.step(self.menu))
        self.step(self.extra)
        self.step(self.reward)
        self.assertFalse(self.step(self.menu))
        self.assertEqual((self.task.completed_batches, self.task.high_grade_batches), (2, 1))
        self.assertEqual(len(self.clicks()), 5)

    def test_ocr_guards_and_visual_precheck(self):
        for word in ("购买", "支付", "取消", "退出", "好友", "设置", "开始烹饪", "商店", "充值"):
            self.assertIsNone(reward_kind([word, "高 级", "点击继续"], matched=True))
        self.assertEqual(reward_kind(["点 击 任 意 处 继 续"]), "EXTRA_CONTINUE")
        self.assertEqual(reward_kind(["额外产出"]), "HIGH_GRADE_REWARD")
        self.assertIsNone(reward_kind(["获得"]))
        self.step(self.extra)
        self.step(self.reward)
        self.assertFalse(self.clicks())
        self.step(self.menu)
        black = Frame(np.zeros_like(self.menu.image))
        self.step(black)
        self.ctx.ocr.recognize.assert_not_called()
        self.step(self.extra, self.menu)
        self.step(self.reward, self.extra)
        self.assertEqual(len(self.clicks()), 1)
        self.ctx.ocr.recognize.side_effect = lambda *_: RecognitionResult(
            True, detail={"matched_texts": ["购买", "点击继续"]})
        self.step(self.extra)
        self.step(self.reward)
        self.assertEqual(len(self.clicks()), 1)

    def test_focus_stop_pause_guard(self):
        self.step(self.menu)
        self.ctx.focus_guard = lambda: False
        self.step(self.extra)
        self.ctx.engine.pause.assert_called_once()
        self.ctx.focus_guard = None
        self.ctx.engine.is_paused = True
        self.step(self.reward)
        self.ctx.engine.is_paused = False
        self.ctx.is_stopped.return_value = True
        self.step(self.extra)
        self.assertEqual(len(self.clicks()), 1)
        self.assertFalse(self.ctx.input.is_button_down())

    def test_diagnose_once_unknown_never_clicked(self):
        self.step(self.menu)
        black = Frame(np.zeros_like(self.menu.image))
        self.ctx.ocr.recognize.side_effect = lambda *_: RecognitionResult(False)
        for _ in range(12):
            self.assertTrue(self.step(black))
        self.ctx.ocr.recognize.assert_called_once()
        files = list((self.ctx.archiver.log_dir / "cook_debug").glob("*.png"))
        self.assertEqual(len(files), 1)
        self.assertEqual(len(self.clicks()), 1)
        self.now += 46
        self.assertFalse(self.step(black))

    def test_grey_button_stops(self):
        grey = self.menu.image.copy()
        gray = cv2.cvtColor(grey, cv2.COLOR_BGR2GRAY)
        grey[700:, 1050:] = gray[700:, 1050:, None]
        self.assertFalse(self.step(Frame(grey)))
        self.assertEqual(self.task.last_state, "食材不足")
        self.assertFalse(self.clicks())

    def test_custom_quantity_resets_each_batch(self):
        self.task = CookTask(self.ctx, CookConfig(batch_size="3"))
        self.assertTrue(self.step(self.menu))
        self.assertEqual(len(self.clicks()), 3)
        self.assertTrue(self.step(self.menu))
        self.assertEqual(len(self.clicks()), 4)
        self.assertFalse(self.ctx.input.is_button_down())

    def test_click_is_cancelled_on_pause_and_resume_during_ocr(self):
        self.step(self.menu)

        def interrupt(*args):
            self.ctx.engine._pause_serial += 1
            return self.read_text(*args)

        self.ctx.ocr.recognize.side_effect = interrupt
        self.step(self.extra)
        self.assertEqual(len(self.clicks()), 1)
        self.assertEqual(self.task.completed_batches, 0)

    def test_shared_runner_consumes_only_cook_frames(self):
        from petit_fish.core.config import load_config
        from petit_fish.fishing.runner import FishingSessionRunner
        from petit_fish.platform.capture import ReplayCapture

        def render():
            self.now += .3
            i = len(self.clicks())
            return [self.menu, self.extra, self.reward, self.menu][i].image

        with patch("petit_fish.fishing.runner.setup_logging"):
            runner = FishingSessionRunner(
                load_config(extra_overrides={"debug": {"log_dir": self.folder.name}}),
                custom_capture=ReplayCapture(render), custom_input=self.ctx.input,
                enable_hotkeys=False, cook_config=CookConfig())
        runner.context.ocr = self.ctx.ocr
        events = []
        runner.event_bus.subscribe("cook_progress", events.append)
        with patch.object(runner.engine, "run") as fish, patch.object(
                runner.context, "wait_interruptible", return_value=True):
            runner.start(blocking=True)
        fish.assert_not_called()
        self.assertEqual(len(self.clicks()), 3)
        self.assertEqual(events[-1].payload, dict(state="已完成", completed_batches=1,
                                                  high_grade_batches=1, dish="当前打开的菜"))
        self.assertFalse(self.ctx.input.is_button_down())

    def test_max_not_filled_and_no_blind_start(self):
        image = self.menu.image.copy()
        image[730:765, 799:982] = 60
        for _ in range(4):
            self.assertTrue(self.step(Frame(image)))
        self.assertFalse(self.step(Frame(image)))
        self.assertEqual(len(self.clicks()), 4)
        self.assertTrue(all(x < 1050 for x, _ in self.clicks()))

    def test_repeated_skip_fallback_is_bounded(self):
        self.step(self.menu)
        for _ in range(5):
            self.step(self.skip)
        self.assertEqual([d["key"] for _, op, d in self.ctx.input.events if op == "key_down"], ["esc", "esc"])
        self.assertEqual(len(self.clicks()), 2)
        self.assertLess(self.clicks()[-1][1], 80)
