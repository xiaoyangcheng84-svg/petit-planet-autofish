"""力气和每日奖励回归。合成局部界面并仅向内存发送按键。"""
from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from petit_fish.core.config import load_config
from petit_fish.core.types import Frame, RecognitionResult
from petit_fish.fishing.actions import LowStaminaRecognizer
from petit_fish.fishing.daily_reward import DailyReward, reward_footer
from petit_fish.fishing.food import (
    cancel_extra_food, can_eat, eat_food, food_cancel_point, food_drawer_open, stamina_message, tool_notice,
)
from petit_fish.fishing.new_fish_dialog import NewFishDialog, dialogue_box_candidate
from petit_fish.platform.input_ctrl import MockInputController
from petit_fish.vision.fishing_hud import Hud, empty_meter, stamina_warning


def ocr_result(text):
    return RecognitionResult(True, .92, detail={"matched_texts": [text]})


def depleted():
    img = np.full((715,1047,3), (94,130,71), np.uint8)
    cv2.ellipse(img, (890,631), (6,9), 0, 0, 360, (43,96,191), 4)
    cv2.rectangle(img, (958,660), (991,683), (45,56,65), -1)
    cv2.polylines(img, [np.array([(969,666),(981,666),(969,678),(981,678)])],
                  False,(226,240,249),2)
    cv2.rectangle(img,(36,65),(671,130),(44,47,48),-1)
    for x in range(70,625,20):
        cv2.rectangle(img,(x,88),(x+13,105),(215,241,251),2)
    return Frame(img)


def popup():
    img = np.full((800,1280,3), (46,37,21), np.uint8)
    for x in range(569,710,16):
        cv2.rectangle(img, (x,764), (x+11,777), (220,241,252),2)
    return Frame(img)


def food_question():
    img = np.full((800, 1280, 3), (170, 110, 40), np.uint8)
    img[588:777, 330:950] = (208, 228, 233)
    folder = Path(__file__).resolve().parents[1] / "assets/templates"
    with np.load(folder / "food_confirmation.npz") as labels:
        for name, x, y in (("again", 883, 444), ("cancel", 883, 501)):
            tpl = labels[name]
            h, w = tpl.shape
            img[y:y+h, x:x+w] = tpl[:, :, None]
    return Frame(img)


class TestFoodReward(unittest.TestCase):
    def setUp(self):
        ctx = self.ctx = MagicMock()
        ctx.input = MockInputController()
        ctx.config = load_config()
        ctx.is_live = True
        ctx.engine.is_paused = False
        ctx.is_stopped.return_value = False
        ctx.last_eat_time = ctx.eat_backoff_until = ctx.food_cancel_until = 0.
        ctx.wait_interruptible.return_value = True
        ctx.ocr.recognize.side_effect = [ocr_result("点击任意处领取奖励"), ocr_result("种星月卡每日福利")]

    def test_offset_zero_with_hidden_rod_and_banner(self):
        frame = depleted()
        self.assertTrue(empty_meter(frame))
        self.assertIsNotNone(tool_notice(frame))
        self.assertTrue(LowStaminaRecognizer().analyze(self.ctx, frame, {}).hit)
        self.ctx.grab_frame.side_effect = [frame, None]
        eat_food(self.ctx)
        self.assertEqual([e[2]["key"] for e in self.ctx.input.events if e[1]=="key_down"], ["z"])
        frame.image[650:,950:] = 0
        self.assertFalse(empty_meter(frame))

    def test_delayed_meter_never_repeats_food_key(self):
        self.ctx.grab_frame.return_value = depleted()
        eat_food(self.ctx)
        self.assertFalse(eat_food(self.ctx))
        keys = [e[2]["key"] for e in self.ctx.input.events if e[1] == "key_down"]
        self.assertEqual(keys, ["z"])

    def test_eat_again_cancels_once_and_backs_off(self):
        dialog = food_question()
        self.ctx.grab_frame.side_effect = [depleted(), dialog, dialog]
        self.assertTrue(eat_food(self.ctx))
        self.assertTrue(cancel_extra_food(self.ctx, dialog))
        self.assertFalse(can_eat(self.ctx))
        events = self.ctx.input.events
        self.assertEqual([e[2]["key"] for e in events if e[1] == "key_down"], ["z"])
        self.assertEqual([e[2] for e in events if e[1] == "move_client"], [{"x": 906, "y": 514}])
        self.assertEqual(sum(e[1] == "mouse_down" for e in events), 1)

    def test_food_question_requires_both_options_on_two_frames(self):
        dialog = food_question()
        other = Frame(dialog.image.copy())
        other.image[431:481, 850:1000] = 0
        self.assertIsNone(food_cancel_point(other))
        self.ctx.grab_frame.return_value = other
        self.assertFalse(cancel_extra_food(self.ctx, dialog))
        self.ctx.config.settle.auto_eat_food = False
        self.ctx.grab_frame.return_value = dialog
        self.assertFalse(cancel_extra_food(self.ctx, dialog))
        self.assertFalse(self.ctx.input.events)

    def test_1080_shifted_food_slot_uses_z_and_ignores_quantity(self):
        for value in (0, 1, 3, 5, 15):
            im = np.full((1080,1920,3), (94,130,71), np.uint8)
            ink = (46,97,197) if value < 10 else (239,246,250)
            cv2.putText(im, str(value), (1660,936), 0, .96, ink, 3)
            cv2.rectangle(im, (1745,949), (1785,978), (45,56,65), -1)
            cv2.putText(im, "13", (1790,950), 0, .8, (239,245,251), 2)
            self.assertIsNone(stamina_warning(Frame(im)))
            cv2.putText(im, "Z", (1757,972), 0, .71, (239,245,251), 3)
            self.assertIs(stamina_warning(Frame(im)), value < 10)

    def test_tool_text_and_disabled(self):
        frame = depleted()
        self.ctx.ocr.recognize.side_effect = [ocr_result("没有力气时无法使用工具，试试摇树或烹饪，获得并食用食物。"),
                                             ocr_result("鱼竿距离过远")]
        self.assertTrue(stamina_message(self.ctx, tool_notice(frame)))
        self.assertFalse(stamina_message(self.ctx, tool_notice(frame)))
        self.ctx.config.settle.auto_eat_food = False
        self.assertFalse(LowStaminaRecognizer().analyze(self.ctx, frame, {}).hit)
        self.assertFalse(eat_food(self.ctx))
        self.assertFalse(self.ctx.input.events)

    def test_one_click_after_same_popup(self):
        frame = popup()
        self.assertIsNotNone(reward_footer(frame))
        self.ctx.grab_frame.side_effect = [frame, None]
        daily = DailyReward()
        self.assertTrue(daily.handle(self.ctx, frame))
        self.assertFalse(daily.handle(self.ctx, frame))
        self.assertEqual([e[1] for e in self.ctx.input.events], ["move_client","mouse_down","mouse_up"])

    def test_glowing_footer_accepted_and_solid_bar_rejected(self):
        # 实机月卡/季卡提示字带发光与抗锯齿，缩放后 nz 约 1920（高于旧上限 1770）
        glow = np.full((800, 1280, 3), (75, 95, 65), np.uint8)
        for x in range(554, 728, 16):
            cv2.rectangle(glow, (x, 756), (x + 10, 773), (230, 240, 248), -1)
        self.assertIsNotNone(reward_footer(Frame(glow)))
        # 实心亮色矩形条（fill > 0.72）仍须拒绝
        bar = np.full((800, 1280, 3), (46, 37, 21), np.uint8)
        cv2.rectangle(bar, (550, 756), (730, 773), (230, 240, 248), -1)
        self.assertIsNone(reward_footer(Frame(bar)))

    def test_changed_screen_never_clicks(self):
        self.ctx.grab_frame.return_value = Frame(np.zeros_like(popup().image))
        DailyReward().handle(self.ctx, popup())
        self.assertFalse(self.ctx.input.events)

    def test_shop_and_disabled_never_click(self):
        self.ctx.ocr.recognize.side_effect = [ocr_result("点击任意处领取奖励"), ocr_result("种星月卡 购买")]
        self.assertFalse(DailyReward().handle(self.ctx,popup()))
        self.ctx.config.settle.auto_claim_daily = False
        self.assertFalse(DailyReward().handle(self.ctx,popup()))
        self.assertFalse(self.ctx.input.events)

    def test_eat_food_never_presses_esc_without_food_drawer_and_closes_real_drawer(self):
        # 1) 进食动画较长或 HUD 短时隐藏（非食物选择栏）：绝不可盲按 Esc 导致主界面弹出游戏 ESC 暂停菜单
        plain = Frame(np.full((800, 1280, 3), (94, 130, 71), np.uint8))
        self.assertFalse(food_drawer_open(plain))
        self.ctx.wait_interruptible.return_value = True
        self.ctx.grab_frame.side_effect = [depleted(), plain, plain, plain, plain, plain]
        self.assertFalse(eat_food(self.ctx))
        keys = [e[2]["key"] for e in self.ctx.input.events if e[1] == "key_down"]
        self.assertEqual(keys, ["z"])
        self.assertNotIn("esc", keys)

        # 2) 按 Z 后真正弹出右侧米白色消耗品抽屉（双帧确认）：允许按 Esc 关闭并退避 60s
        drawer_img = np.full((800, 1280, 3), (88, 95, 115), np.uint8)
        drawer_img[:, 880:1278] = (212, 234, 242)
        drawer = Frame(drawer_img)
        self.assertTrue(food_drawer_open(drawer))
        self.ctx.input = MockInputController()
        self.ctx.last_eat_time = self.ctx.eat_backoff_until = 0.
        self.ctx.grab_frame.side_effect = [depleted(), drawer, drawer]
        self.assertTrue(eat_food(self.ctx))
        keys2 = [e[2]["key"] for e in self.ctx.input.events if e[1] == "key_down"]
        self.assertEqual(keys2, ["z", "esc"])

    def test_new_fish_dialog_clicks_through_multipage_and_credits_catch(self):
        # 1) 构造底部中央暖米白对话框气泡，应通过视觉预筛
        import time
        from unittest.mock import patch

        dlg_img = np.full((800, 1280, 3), (75, 110, 145), np.uint8)
        cv2.rectangle(dlg_img, (260, 560), (1020, 745), (218, 236, 245), -1)
        for y in (615, 655, 695):
            cv2.line(dlg_img, (320, y), (920, y), (55, 60, 72), 4)
        dlg_frame = Frame(dlg_img)
        self.assertTrue(dialogue_box_candidate(dlg_frame))

        # 2) 收线后进入新鱼双页对话（第 1 页含“钓到了”，第 2 页纯趣味科普文案），须连续左键点击 2 次直至回到 Hud.READY 并计入渔获
        ready_frame = Frame(np.full((800, 1280, 3), (60, 120, 80), np.uint8))
        self.ctx.wait_interruptible.return_value = True
        self.ctx.recent_reel_lost_hud_at = time.perf_counter()
        self.ctx.recent_reel_was_gold = True
        self.ctx.stats.catches = 0
        self.ctx.stats.gold_catches = 0
        self.ctx.stats.missed_bites = 1
        self.ctx.navigator = None
        self.ctx.grab_frame.side_effect = [dlg_frame, dlg_frame, ready_frame]
        # 依次返回：页1底部、页1顶部、页2底部、页2顶部
        self.ctx.ocr.recognize.side_effect = [
            ocr_result("太好了！钓到了从未见过的星光鱼！"),
            RecognitionResult(False, 0.0, detail={"matched_texts": []}),
            ocr_result("听说它喜欢在月光下吹泡泡，已收入图鉴。"),
            RecognitionResult(False, 0.0, detail={"matched_texts": []}),
        ]
        handler = NewFishDialog()
        with patch("petit_fish.fishing.new_fish_dialog.classify_hud",
                   side_effect=[Hud.UNKNOWN, Hud.UNKNOWN, Hud.UNKNOWN, Hud.UNKNOWN, Hud.UNKNOWN, Hud.READY]):
            self.assertTrue(handler.handle(self.ctx, dlg_frame))
        clicks = [e for e in self.ctx.input.events if e[1] == "mouse_down"]
        self.assertEqual(len(clicks), 2)
        self.assertEqual(self.ctx.stats.catches, 1)
        self.assertEqual(self.ctx.stats.gold_catches, 1)
        self.assertEqual(self.ctx.stats.missed_bites, 0)
        self.assertEqual(self.ctx.recent_reel_lost_hud_at, 0.0)

    def test_new_fish_dialog_never_clicks_menus_shop_friends_or_empty_cutscene(self):
        import time
        from unittest.mock import patch

        dlg_img = np.full((800, 1280, 3), (75, 110, 145), np.uint8)
        cv2.rectangle(dlg_img, (260, 560), (1020, 745), (218, 236, 245), -1)
        for y in (615, 655, 695):
            cv2.line(dlg_img, (320, y), (920, y), (55, 60, 72), 4)
        dlg_frame = Frame(dlg_img)

        # 商城/ESC设置/好友面板/空文字特写动画 均绝不可点击
        cases = [
            ("shop", ocr_result("点击屏幕继续"), ocr_result("购买物品 取消")),
            ("esc_menu", ocr_result("返回登录 退出游戏"), RecognitionResult(False, 0.0, detail={"matched_texts": []})),
            ("friends", ocr_result("联机设置 星空码"), RecognitionResult(False, 0.0, detail={"matched_texts": []})),
            ("cutscene_no_text", RecognitionResult(False, 0.0, detail={"matched_texts": []}), RecognitionResult(False, 0.0, detail={"matched_texts": []})),
        ]
        for name, bot_ocr, top_ocr in cases:
            with self.subTest(case=name):
                self.ctx.input = MockInputController()
                self.ctx.recent_reel_lost_hud_at = time.perf_counter()
                self.ctx.ocr.recognize.side_effect = [bot_ocr, top_ocr]
                handler = NewFishDialog()
                with patch("petit_fish.fishing.new_fish_dialog.classify_hud", return_value=Hud.UNKNOWN):
                    self.assertFalse(handler.handle(self.ctx, dlg_frame))
                self.assertFalse(self.ctx.input.events, f"{name} 不应触发新鱼对话框点击")
