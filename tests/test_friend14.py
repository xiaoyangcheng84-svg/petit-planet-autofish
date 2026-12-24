"""好友总结关闭回归。用真实图像和本地 OCR 模型，全部鼠标操作只写入内存。"""
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from petit_fish.core.config import load_config
from petit_fish.core.types import Frame, OverlayBox, PixelRect, RecognitionResult
from petit_fish.fishing import friend_summary as fs
from petit_fish.fishing.actions import FishingContext
from petit_fish.fishing.daily_reward import DailyReward
from petit_fish.fishing.new_fish_dialog import NewFishDialog, _FORBIDDEN_KEYWORDS
from petit_fish.platform.input_ctrl import MockInputController
from petit_fish.vision.fishing_hud import Hud
from petit_fish.vision.recognizers import shared_ocr
from petit_fish.vision.roi import imread_unicode

PHOTOS = Path(__file__).resolve().parent / "fixtures/photos"
ORIGINAL = imread_unicode(PHOTOS / "new_features/好友互动总结_游戏窗口.png")
SIZES = ((640, 360), (960, 540), (1280, 720), (1920, 1080), (2560, 1440),
         (2560, 1600), (2520, 1080))


def text_result(title="好友互动总结", body="结成挚友"):
    return RecognitionResult(True, .97, detail={"matched_texts": [title, body]},
                             overlays=[OverlayBox(PixelRect(30, 20, 230, 32)),
                                       OverlayBox(PixelRect(566, 445, 112, 41))])


def context():
    ctx = MagicMock()
    ctx.is_live = True
    ctx.engine.is_paused = False
    ctx.is_stopped.return_value = False
    ctx.wait_interruptible.return_value = True
    ctx.focus_guard.return_value = True
    ctx.ocr.recognize.return_value = text_result()
    ctx.input = MockInputController()
    ctx.config = load_config()
    ctx.food_cancel_until = 0.
    ctx.daily_reward = DailyReward()
    ctx.new_fish_dialog = NewFishDialog()
    ctx.friend_summary = fs.FriendSummaryHandler()
    ctx.recent_reel_lost_hud_at = time.perf_counter()
    return ctx


def game_window(w, h):
    scale = min(w/640, h/360)
    x, y = round((w-640*scale)/2), round((h-360*scale)/2)
    image = np.zeros((h, w, 3), np.uint8)
    image[y:h-y, x:w-x] = cv2.resize(ORIGINAL, (w-2*x, h-2*y))
    return Frame(image), x, y, scale


class FriendSummaryTests(unittest.TestCase):
    def test_real_ocr_and_full_overlay_pipeline(self):
        for w, h in SIZES:
            with self.subTest(size=(w, h)):
                frame, x0, y0, s = game_window(w, h)
                ctx = context()
                ctx.ocr = shared_ocr
                ctx.grab_frame.side_effect = (Frame(frame.image.copy()), Frame(np.zeros_like(frame.image)))
                self.assertTrue(FishingContext.handle_overlay(ctx, frame))
                self.assertEqual([e[1] for e in ctx.input.events], ["move_client", "mouse_down", "mouse_up"])
                pos = ctx.input.events[0][2]
                # 亮核中心约 (531,61)，黄色 ? 在 x=505，结成挚友在 y=280。
                self.assertLess(abs((pos["x"]-x0)/s-531), 2)
                self.assertLess(abs((pos["y"]-y0)/s-61), 2)
                self.assertGreater(int(frame.image[pos["y"], pos["x"], 2]), 175)
                self.assertEqual(ctx.friend_summary.attempts, 0)
                self.assertEqual(ctx.grab_frame.call_count, 2)

    def test_all_ordinary_screens_never_reach_ocr(self):
        paths = sorted((PHOTOS / "codex_01a29d07").glob("*.png"))
        paths.extend((PHOTOS / "on_error_samples").glob("*.png"))
        self.assertEqual(len(paths), 23)
        paths.append(PHOTOS / "new_features/好友互动总结_全屏截图.jpg")
        ctx = context()
        for path in paths:
            with self.subTest(path=path.name):
                frame = Frame(imread_unicode(path))
                self.assertFalse(fs.FriendSummaryHandler().handle(ctx, frame))
        ctx.ocr.recognize.assert_not_called()
        self.assertFalse(ctx.input.events)

    def test_other_overlays_cannot_trigger_friend_close(self):
        cases = {}
        for name in ("menu", "shop", "new fish", "daily", "drawer"):
            bg = np.full((800, 1280, 3), (61, 42, 35), np.uint8)
            if name == "daily":
                for x in range(569, 710, 16):
                    cv2.rectangle(bg, (x, 764), (x+11, 777), (220, 241, 252), 2)
            elif name == "new fish":
                bg[560:745, 260:1020] = (218, 236, 245)
                bg[620:714:25, 320:920] = (55, 60, 72)
            elif name == "drawer":
                bg[:, 880:] = (218, 236, 245)
            else:
                bg[210:600, 256:1024] = (218, 236, 245)
                bg[240:450:45, 370:930] = (55, 60, 72)
                if name == "shop":
                    bg[570:621, 680:952] = (40, 184, 247)
            cases[name] = bg
        for name, image in cases.items():
            with self.subTest(name=name):
                ctx = context()
                self.assertFalse(ctx.friend_summary.handle(ctx, Frame(image)))
                ctx.ocr.recognize.assert_not_called()
                self.assertFalse(ctx.input.events)

    def test_ocr_context_title_danger_and_throttle(self):
        bad = [text_result("好友列表"), text_result(body=""), text_result("好友互动总结", "设置"),
               text_result("新鱼图鉴"), text_result("领取奖励"), text_result("互动总结"),
               RecognitionResult(False)]
        bad.extend(text_result(body="结成挚友"+word) for word in ("购买", "支付", "充值", "删除好友"))
        for result in bad:
            ctx = context()
            ctx.ocr.recognize.return_value = result
            for _ in range(2):
                self.assertFalse(ctx.friend_summary.handle(ctx, Frame(ORIGINAL)))
            self.assertEqual(ctx.ocr.recognize.call_count, 1)
            self.assertFalse(ctx.input.events)
        ctx = context()
        ctx.ocr.recognize.side_effect = RuntimeError("OCR unavailable")
        self.assertFalse(ctx.friend_summary.handle(ctx, Frame(ORIGINAL)))
        self.assertFalse(ctx.input.events)

    def test_no_ocr_or_input_for_ready_map_food_or_reward(self):
        for fn, value in (("classify_hud", Hud.READY), ("classify_hud", Hud.MAP),
                          ("food_drawer_open", True), ("reward_footer", np.zeros((5, 5)))):
            ctx = context()
            with patch.object(fs, fn, return_value=value):
                self.assertFalse(ctx.friend_summary.handle(ctx, Frame(ORIGINAL)))
            ctx.ocr.recognize.assert_not_called()
            self.assertFalse(ctx.input.events)

    def test_cross_missing_or_replaced_by_help_dot_or_square_never_clicks(self):
        self.assertIn("好友", _FORBIDDEN_KEYWORDS)
        for which in ("blank", "help", "dot", "square", "no bookmark"):
            image = ORIGINAL.copy()
            image[53:70, 523:540] = (47, 45, 52)
            if which == "help":
                image[53:70, 523:540] = ORIGINAL[52:69, 496:513]
            elif which == "dot":
                cv2.circle(image, (531, 61), 6, (222, 245, 248), -1)
            elif which == "square":
                image[56:67, 526:537] = (222, 245, 248)
            elif which == "no bookmark":
                image[38:77, 518:544] = (78, 53, 27)
                image[53:70, 523:540] = ORIGINAL[53:70, 523:540]
            with self.subTest(which=which):
                ctx = context()
                frame = Frame(image)
                self.assertFalse(FishingContext.handle_overlay(ctx, frame))
                ctx.ocr.recognize.assert_not_called()
                self.assertFalse(ctx.input.events)

    def test_new_fish_dialog_never_uses_stale_click_on_friend_panel(self):
        ctx = context()
        ctx.ocr.recognize.side_effect = [text_result("开始新鱼图鉴"), RecognitionResult(False)]
        ctx.grab_frame.return_value = Frame(ORIGINAL)
        with patch("petit_fish.fishing.new_fish_dialog.classify_hud", return_value=Hud.UNKNOWN):
            ctx.new_fish_dialog.handle(ctx, Frame(np.zeros_like(ORIGINAL)), count_catch=False)
        self.assertFalse(ctx.input.events)

    def test_second_frame_focus_and_interrupt_checks(self):
        first = Frame(ORIGINAL)
        other_title = ORIGINAL.copy()
        other_title[45:85, 100:239] = (78, 53, 27)
        for change in ("title", "absent", "shape", "paused", "stopped", "focus", "interrupt"):
            with self.subTest(change=change):
                ctx = context()
                def fresh():
                    if change == "title":
                        return Frame(other_title)
                    if change == "absent":
                        return None
                    if change == "shape":
                        return game_window(1280, 720)[0]
                    ctx.engine.is_paused = change == "paused"
                    ctx.is_stopped.return_value = change == "stopped"
                    ctx.focus_guard.return_value = change != "focus"
                    return first
                ctx.wait_interruptible.return_value = change != "interrupt"
                ctx.grab_frame.side_effect = fresh
                self.assertTrue(ctx.friend_summary.handle(ctx, first))
                self.assertFalse(ctx.input.events)

    def test_repeated_clicks_are_bounded(self):
        ctx = context()
        handler = ctx.friend_summary
        frame = Frame(ORIGINAL)
        ctx.grab_frame.return_value = frame
        with patch.object(fs, "time") as clock:
            for now in (50., 52., 54.):
                clock.perf_counter.return_value = now
                self.assertTrue(handler.handle(ctx, frame))
                self.assertFalse(handler.handle(ctx, frame))
            clock.perf_counter.return_value = 68.9
            self.assertFalse(handler.handle(ctx, frame))
        self.assertEqual(sum(e[1] == "mouse_down" for e in ctx.input.events), 3)
        self.assertEqual(ctx.ocr.recognize.call_count, 3)
