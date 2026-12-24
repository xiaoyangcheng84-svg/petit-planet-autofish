"""用合成画面和离线鼠标验证雪天从补检到实线圈确认的过程。"""
from dataclasses import replace
import math
from unittest.mock import MagicMock, patch
import unittest

import cv2
import numpy as np

from petit_fish.core.config import FishShadowConfig, load_config
from petit_fish.core.types import FishTargetFilter, FishingStats, Frame
from petit_fish.fishing import live
from petit_fish.platform.input_ctrl import MockInputController
from petit_fish.vision.cast_aim import follow_shadow, ring_geometry
from petit_fish.vision.fish_shadow import FishShadowDetector
from petit_fish.vision.fishing_hud import _cast_float_at, cast_marker, Hud
from petit_fish.vision.snow import snow_bodies, snow_sea_core


def water(point=None, *, river=False, marker=None, zoom=1.):
    img = np.full((800, 1280, 3), (101, 92, 34) if river else (82, 52, 21), np.uint8)
    if river:
        img[485:] = (248, 176, 129)
    for x in range(65, 1190, 190):
        cv2.circle(img, (x, 230), 6, (255, 224, 190), -1)
    if point:
        color = (74, 43, 13) if river else (99, 61, 19)
        cv2.ellipse(img, point, (round(32*zoom), round(17*zoom)), 25, 0, 360, color, -1)
    if marker:
        x, y = marker
        cv2.ellipse(img, (x, y+8), (56, 38), 0, 0, 360, (222, 242, 238), 3)
        tpl = _cast_float_at(zoom)
        h, w = tpl.shape
        roi = img[y-h//2:y-h//2+h, x-w//2:x-w//2+w]
        roi[tpl > 95] = tpl[tpl > 95, None]
    return Frame(img)


class SnowFishingTests(unittest.TestCase):
    def test_dim_float_needs_both_snow_water_and_ring(self):
        for color, ring, expected in (((85, 50, 23), True, True),
                                      ((85, 50, 23), False, False),
                                      ((148, 142, 42), True, False),
                                      ((58, 44, 14), True, False)):
            with self.subTest(color=color, ring=ring):
                img = np.full((800, 1280, 3), color, np.uint8)
                if ring:
                    for angle in range(0, 360, 12):
                        cv2.ellipse(img, (640, 265), (65, 46), 0, angle, angle+6, (250, 226, 207), 2)
                # 只有虚线圈和雪花时没有漂，识别出漂也不能把虚线圈当实线。
                cv2.circle(img, (651, 242), 5, (255, 220, 178), -1)
                frame = Frame(img)
                self.assertIsNone(cast_marker(frame))
                tpl = _cast_float_at(1.1)
                h, w = tpl.shape
                roi = img[256-h//2:256-h//2+h, 640-w//2:640-w//2+w]
                roi[tpl > 90] = (.63*tpl[tpl > 90, None]).astype(np.uint8)
                found = cast_marker(frame)
                if expected:
                    self.assertIsNotNone(found)
                    self.assertLess(math.dist(found, (640, 256)), 3)
                    self.assertIsNone(ring_geometry(frame, found))
                else:
                    self.assertIsNone(found)

    def test_turn_at_snow_shallows_uses_current_pixels(self):
        # 转镜后浅滩占据局部窗口下部，普通亮度分割会把整块深水当作暗核。
        hsv = np.full((800, 1280, 3), (106, 187, 85), np.uint8)
        hsv[247:269] = (108, 211, 118)
        hsv[269:] = (92, 200, 157)
        previous = (640, 275)
        for point in ((640, 239), (628, 229), (607, 230), None):
            sample = hsv.copy()
            if point:
                cv2.ellipse(sample, point, (29, 15), 20, 0, 360, (103, 196, 131), -1)
            frame = Frame(cv2.cvtColor(sample, cv2.COLOR_HSV2BGR))
            found = follow_shadow(frame, previous)
            if point:
                self.assertIsNotNone(found)
                self.assertLess(math.dist(found, point), 4)
                previous = found
            else:
                self.assertIsNone(found)

    def test_dark_river_and_bright_sea(self):
        for river in (False, True):
            for width in (960, 1280, 2560):
                with self.subTest(river=river, width=width):
                    frame = Frame(cv2.resize(water((640, 267), river=river).image, (width, width*5//8)))
                    result = FishShadowDetector(FishShadowConfig()).detect(frame, farm=river)
                    self.assertTrue(result.hit)
                    self.assertEqual(len(result.detail["candidates"]), 1)
                    fish = result.detail["best"]
                    self.assertEqual(fish.label, "river_blue" if river else "sea_snow")
                    self.assertLess(math.dist(fish.center, (width*.5, width*267/1280)), 5)
                    gold = FishShadowConfig(filter_mode=FishTargetFilter.GOLD_ONLY)
                    self.assertFalse(FishShadowDetector(gold).detect(frame, farm=river).hit)

    def test_player_mask_waits_for_clear_water(self):
        detector = FishShadowDetector(FishShadowConfig())
        blocked = detector.detect(water((596, 382), river=True), farm=True)
        self.assertFalse(blocked.hit)
        self.assertTrue(detector.detect(water((596, 280), river=True), farm=True).hit)

    def test_snowflakes_ring_and_shadow_cannot_hold_lock(self):
        frame = water(marker=(640, 258))
        cv2.ellipse(frame.image, (680, 284), (20, 10), 20, 0, 360, (42, 25, 11), -1)
        self.assertFalse(list(snow_bodies(frame.image, cv2.cvtColor(frame.image, cv2.COLOR_BGR2HSV))))
        self.assertIsNone(snow_sea_core(cv2.cvtColor(frame.image[162:371, 536:745], cv2.COLOR_BGR2HSV)))
        # 远离原鱼身的目标不能被拖回画面中心。
        self.assertIsNone(follow_shadow(water((722, 266)), (640, 266)))

    def test_shallows_and_same_hue_wave_do_not_hold_lock(self):
        shallow = water((640, 269))
        shallow.image[270:] = (158, 144, 34)
        wave = water()
        cv2.ellipse(wave.image, (640, 269), (31, 13), 20, 0, 360, (112, 66, 20), -1)
        for frame in (shallow, wave):
            self.assertIsNone(snow_sea_core(cv2.cvtColor(frame.image[165:374, 536:745], cv2.COLOR_BGR2HSV)))

    def test_follow_across_zoom_and_float(self):
        previous = (570, 270)
        for j in range(12):
            point = (570+j*9, 270)
            frame = water(point, zoom=1.+min(j, 6)/10, marker=(640, 262))
            marker = cast_marker(frame)
            self.assertIsNotNone(marker)
            self.assertIsNotNone(ring_geometry(frame, marker))
            tracked = follow_shadow(frame, previous)
            self.assertIsNotNone(tracked)
            self.assertLess(math.dist(point, tracked), 12)
            previous = tracked

    def test_large_snow_fish_remains_visible_after_zoom(self):
        for scale in (1.6, 2.2):
            frame = water((640, 270), zoom=scale)
            point = follow_shadow(frame, (635, 269))
            self.assertIsNotNone(point)
            self.assertLess(math.dist(point, (640, 270)), 5)

    def _cast(self, reappear, *, label="sea_snow"):
        ctx = MagicMock()
        ctx.config = load_config(extra_overrides={"mode": "patrol", "settle": {"auto_eat_food": False}})
        ctx.stats = FishingStats()
        ctx.is_stopped.return_value = False
        ctx.last_frame = water((520, 270))
        ctx.target_fish = FishShadowDetector(FishShadowConfig()).detect(ctx.last_frame).detail["best"]
        self.assertEqual(ctx.target_fish.label, "sea_snow")
        ctx.target_fish = replace(ctx.target_fish, label=label)
        marker = [640, 262]
        ticks = 0
        events = []

        def event(op, data):
            events.append((ticks, op))
            if op == "move_relative":
                marker[0] += data["dx"]
                marker[1] += data["dy"]

        def wait(_):
            nonlocal ticks
            ticks += 1
            return True

        def grab():
            point = (520+min(ticks, 8)*5, 270) if ticks <= 2 or (reappear and ticks >= 7) else None
            return water(point, marker=tuple(marker), zoom=1.4)

        ctx.input = MockInputController(on_event=event)
        ctx.wait_interruptible.side_effect = wait
        ctx.grab_frame.side_effect = grab
        with (patch.object(live, "time") as tm,
              patch.object(live, "classify_hud", side_effect=lambda f: Hud.READY if f is ctx.last_frame else Hud.CAST),
              patch.object(live, "low_stamina_hud", return_value=False),
              patch.object(live, "_cast_failed", return_value=False)):
            tm.perf_counter.side_effect = lambda: ticks*.05
            ok = live.cast(ctx, ctx.target_fish.center)
        self.assertFalse(ctx.input.is_button_down())
        self.assertFalse(any(3 <= t < 7 and op == "move_relative" for t, op in events))
        self.assertTrue(any(t <= 2 and op == "move_relative" for t, op in events))
        self.assertEqual(sum(op == "mouse_up" for t, op in events), 1)
        return (ok, ctx.stats.casts), [(t, op, data) for (t, op), (_, _, data) in zip(events, ctx.input.events)]

    def test_cast_waits_through_short_occlusion(self):
        self.assertEqual(self._cast(True)[0], (True, 1))

    def test_cast_lost_fish_cannot_use_empty_ring(self):
        self.assertEqual(self._cast(False)[0], (False, 0))

    def test_snow_label_does_not_change_cast_controls(self):
        for visible in (True, False):
            expected = self._cast(visible, label="fish_shadow")
            self.assertEqual(self._cast(visible), expected)
