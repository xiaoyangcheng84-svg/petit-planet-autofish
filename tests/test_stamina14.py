"""实机零力气截图和可中断的模拟时钟，全部输入写入内存。"""
from pathlib import Path
import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from petit_fish.core.config import load_config
from petit_fish.core.events import EventBus
from petit_fish.core.types import FishShadowCandidate, Frame, PixelRect, RecognitionResult
from petit_fish.fishing import food, live
from petit_fish.fishing.actions import FishingContext, build_fishing_registry
from petit_fish.pipeline.engine import PipelineEngine
from petit_fish.pipeline.schema import PipelineSpec
from petit_fish.platform.input_ctrl import MockInputController
from petit_fish.vision.fishing_hud import Hud, classify_hud, empty_meter, stamina_warning
from petit_fish.vision.roi import imread_unicode

ROOT = Path(__file__).resolve().parents[1]
PHOTOS = ROOT / "tests/fixtures/photos"


def ready(digits="", *, key="Z", red=False):
    img = np.full((800, 1280, 3), (140, 98, 4), np.uint8)
    img[723:773, 1128:1181] = imread_unicode(ROOT / "assets/templates/hud_rod.png")
    color = (30, 105, 225) if red else (245, 245, 245)
    cv2.putText(img, digits, (1020 - max(0, len(digits)-1)*15, 658), 0, .74, color, 3)
    cv2.putText(img, key, (1087, 688), 0, .5, (235, 245, 255), 2)
    return Frame(img)


class TestStamina14(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene = imread_unicode(next((PHOTOS / "on_error_samples").glob("*085705*.png")))
        cls.zero = Frame(cv2.resize(cls.scene, (1280, 800), interpolation=cv2.INTER_AREA))

    def setUp(self):
        cfg = load_config(extra_overrides={"mode": "fixed", "settle": {"auto_eat_food": True}})
        ctx = self.ctx = FishingContext(cfg, MagicMock(), MockInputController(), EventBus(), MagicMock())
        ctx.is_live = True
        ctx.capture.grab.return_value = self.zero
        ctx.ocr = MagicMock()
        spec = PipelineSpec.from_file(ROOT / "assets/pipelines/fishing_fixed.json")
        spec.entry = "CheckStamina"
        spec.nodes[spec.entry].next = []
        self.engine = PipelineEngine(spec, build_fishing_registry(), ctx)
        ctx.bind_engine(self.engine)
        self.now = 100.
        self.messages = []
        ctx.event_bus.subscribe("error", lambda ev: self.messages.append(ev.payload["message"]))
        clock = patch.object(food, "time")
        clock.start().perf_counter.side_effect = lambda: self.now
        self.addCleanup(clock.stop)

        def wait(seconds):
            self.now += seconds
            return not self.engine.is_paused and not self.engine.is_stopped

        self.engine.wait_interruptible = wait

    def keys(self):
        return [data["key"] for _, op, data in self.ctx.input.events if op == "key_down"]

    def test_real_zero_and_banner_across_scales(self):
        for h in (360, 400, 600, 720, 800, 1000, 1200, 1600):
            f = Frame(cv2.resize(self.scene, (round(h*1.6), h), interpolation=cv2.INTER_AREA))
            self.assertEqual(classify_hud(f), Hud.READY)
            self.assertTrue(empty_meter(f))
            self.assertIs(stamina_warning(f), True)
            self.assertIsNotNone(food.tool_notice(f))

    def test_no_food_on_fishing_photos(self):
        paths = sorted((PHOTOS / "codex_01a29d07").glob("*.png"))
        paths.extend((PHOTOS / "on_error_samples").glob("*action_fail*.png"))
        self.assertEqual(len(paths), 22)
        for path in paths:
            sample = Frame(imread_unicode(path))
            self.assertIsNot(stamina_warning(sample), True, path.name)
            self.assertFalse(empty_meter(sample), path.name)

    def test_non_z_mark_and_multiple_digits_are_not_zero(self):
        self.assertIsNone(stamina_warning(ready("0", key="X", red=True)))
        for value in range(1, 21):
            self.assertFalse(empty_meter(ready(str(value), red=True)), value)
        self.assertIs(stamina_warning(ready("15")), False)
        self.assertIs(stamina_warning(ready("3", red=True)), True)

    def test_zero_pipeline_stops_after_three_keys_without_fish_or_ocr(self):
        self.engine.run()
        self.assertTrue(self.engine.is_stopped)
        self.assertEqual(self.ctx.food_recovery.failures, 3)
        self.assertEqual(self.keys(), ["z"] * 3)
        self.assertEqual(self.ctx.stats.stamina_refills, 0)
        self.assertEqual(self.ctx.stats.errors, 0)
        self.assertEqual(len(self.messages), 1)
        self.assertIn("食物可能耗尽", self.messages[0])
        self.assertTrue(36 <= self.now-100 < 50)
        self.assertFalse(food.eat_food(self.ctx))
        self.ctx.ocr.recognize.assert_not_called()
        self.ctx.archiver.archive_error.assert_not_called()

    def test_real_zero_blocks_cast_even_in_cooldown_then_focus_loss_cancels(self):
        self.ctx.last_eat_time = self.now
        self.ctx.last_frame = self.zero
        self.ctx.target_fish = FishShadowCandidate(PixelRect(400, 300, 15, 10), .9, False, .01)
        self.ctx.focus_guard = lambda: False
        with patch.object(live, "_cast_failed") as failed:
            self.assertFalse(live.cast(self.ctx, (407, 305)))
        self.assertTrue(self.engine.is_paused)
        self.assertFalse(self.ctx.input.events)
        failed.assert_not_called()

    def test_real_zero_during_cast_releases_before_eating_and_no_aim_timeout(self):
        self.ctx.last_frame = ready()
        self.ctx.target_fish = FishShadowCandidate(PixelRect(400, 300, 15, 10), .9, False, .01)
        with self.assertLogs(live.log, level="WARNING") as logs, patch.object(live, "_cast_failed") as failed:
            self.assertFalse(live.cast(self.ctx, (407, 305)))
        self.assertIn("reason=empty_meter", logs.output[0])
        self.assertEqual([event for _, event, _ in self.ctx.input.events],
                         ["mouse_down", "mouse_up", "key_down", "key_up"])
        failed.assert_not_called()

    def test_delayed_recovery_and_valid_cast_reset_streak(self):
        self.assertTrue(food.eat_food(self.ctx))
        self.now += 15
        self.ctx.capture.grab.side_effect = [self.zero] * 3 + [ready("15")] * 2
        self.assertTrue(food.eat_food(self.ctx))
        self.assertEqual(self.ctx.stats.stamina_refills, 1)
        self.assertEqual(self.ctx.food_recovery, food.FoodRecovery())
        self.ctx.food_recovery = food.FoodRecovery(failures=2, pending=True)
        self.assertTrue(live._record_cast(self.ctx, (500, 221)))
        self.assertEqual(self.ctx.food_recovery, food.FoodRecovery())

    def test_low_but_nonzero_and_hidden_meter_do_not_trigger_stop(self):
        self.ctx.capture.grab.return_value = ready("3", red=True)
        for _ in range(4):
            self.assertTrue(food.eat_food(self.ctx))
            self.now += 65.
        self.assertFalse(self.engine.is_stopped)
        self.assertEqual(self.ctx.food_recovery.failures, 0)
        self.ctx.capture.grab.return_value = ready()
        self.assertFalse(food.eat_food(self.ctx))
        self.assertEqual(self.keys(), ["z"] * 4)

    def test_ocr_only_prompt_confirmation_is_bounded(self):
        img = self.zero.image.copy()
        img[590:720, 990:1155] = (140, 98, 4)
        self.ctx.capture.grab.return_value = Frame(img)
        self.assertFalse(empty_meter(Frame(img)))
        self.ctx.ocr.recognize.return_value = RecognitionResult(
            True, .98, detail={"matched_texts": ["没有力气时无法使用工具"]})
        for _ in range(3):
            food.eat_food(self.ctx)
            self.now += 30
        self.assertTrue(self.engine.is_stopped)
        self.assertEqual(self.keys(), ["z"] * 3)

    def test_disabled_food_or_pause_never_presses_key(self):
        self.engine.pause()
        self.assertFalse(food.eat_food(self.ctx))
        self.engine.resume()
        self.ctx.config.settle.auto_eat_food = False
        self.ctx.target_fish = FishShadowCandidate(PixelRect(400, 300, 15, 10), .9, False, .01)
        self.ctx.last_frame = self.zero
        self.assertFalse(live.cast(self.ctx, (407, 305)))
        self.assertTrue(self.engine.is_stopped)
        self.assertFalse(self.ctx.input.events)

    def test_pause_or_stop_during_backoff_cancels_further_attempts(self):
        self.assertTrue(food.eat_food(self.ctx))
        for callback in (self.engine.pause, self.engine.stop):
            self.engine.resume()
            self.engine.wait_interruptible = MagicMock(side_effect=lambda _: callback() or False)
            food.handle_exhausted(self.ctx)
            self.assertEqual(self.keys(), ["z"])
            self.assertFalse(self.ctx.input.is_button_down())
            self.assertFalse(self.messages)
