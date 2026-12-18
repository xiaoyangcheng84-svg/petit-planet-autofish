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
from petit_fish.fishing.food import eat_food, stamina_message, tool_notice
from petit_fish.platform.input_ctrl import MockInputController
from petit_fish.vision.fishing_hud import empty_meter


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


class TestFoodReward(unittest.TestCase):
    def setUp(self):
        ctx = self.ctx = MagicMock()
        ctx.input = MockInputController()
        ctx.config = load_config()
        ctx.is_live = True
        ctx.engine.is_paused = False
        ctx.is_stopped.return_value = False
        ctx.last_eat_time = ctx.eat_backoff_until = 0.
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
