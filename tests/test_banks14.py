"""渔场光影回归。曝光变体与合成岸线不等同于实机昼夜录像。"""
from pathlib import Path
import unittest

import cv2
import numpy as np

from petit_fish.navigation import farm
from petit_fish.navigation.platform_edge import flower_corner_heading
from petit_fish.vision.roi import imread_unicode

PHOTOS = Path(__file__).resolve().parent / "fixtures/photos/codex_01a29d07"
GAINS = (.55, .65, .75, .85, .95, 1., 1.05, 1.15, 1.25, 1.35)


def photo(index):
    return imread_unicode(next(PHOTOS.glob(f"{index:02}_*.png")))


def marked_straight(water, land, slope):
    # 在对岸花瓣下方加茎，保证测试的确具有红花候选。
    hsv = np.full((200, 320, 3), (35, 75, 104), np.uint8)
    hsv[50:] = water
    y, x = np.indices(hsv.shape[:2])
    hsv[y >= 110+slope*(x-160)] = land
    cv2.ellipse(hsv, (160, 25), (9, 5), 0, 0, 360, (165, 147, 64), -1)
    hsv[30:36, 156:164] = (87, 159, 26)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


class BankLightingTests(unittest.TestCase):
    def test_14_18_19_exposure_and_straight_bank_controls(self):
        for index in (14, 18, 19):
            original = photo(index)
            self.assertTrue(farm.bank_view(original)[0])
            resized = cv2.resize(original, (320, 200))
            straight = resized.copy()
            # 完整保留对岸红花。去掉近岸夹角，或用左侧真实雪岸镜像覆盖右侧水道。
            if index == 14:
                straight[114:] = straight[154:155]
            else:
                straight[93:, 160:] = straight[93:, :160][:, ::-1]
            for gain in GAINS:
                with self.subTest(index=index, gain=gain):
                    self.assertTrue(farm.bank_view(cv2.convertScaleAbs(resized, alpha=gain))[0])
                    negative = cv2.convertScaleAbs(straight, alpha=gain)
                    self.assertFalse(farm.bank_view(negative)[0])
                    self.assertFalse(farm.bank_view(negative, stalled=True)[0])

    def test_15_phone_photo_petals_with_and_without_corner(self):
        # 15 是手机竖拍局部，不含可用完整游戏岸线。复用交接记录中花簇原片的裁剪范围，
        # 分别贴在同一配色的合成转角和直岸，检查夜间缩小及压缩造成的花瓣断裂。
        source = photo(15)
        y, x = np.indices((200, 320))
        for width in range(280, 421, 20):
            for method in (cv2.INTER_LINEAR, cv2.INTER_AREA):
                with self.subTest(width=width, method=method):
                    scale = width / 4220
                    small = cv2.resize(source, (round(source.shape[1]*scale), round(source.shape[0]*scale)),
                                       interpolation=method)
                    patch = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[
                        round(865*scale):round(1170*scale), round(420*scale):round(890*scale)]
                    for corner in (True, False):
                        hsv = np.full((200, 320, 3), (105, 97, 187), np.uint8)
                        hsv[50:] = (64, 121, 90)
                        hsv[y >= np.rint(110+.52*abs(x-160)*corner)] = (62, 131, 91)
                        left = 160-patch.shape[1]//2
                        hsv[18:18+len(patch), left:left+patch.shape[1]] = patch
                        heading = flower_corner_heading(hsv, y >= 50)
                        if corner:
                            self.assertAlmostEqual(heading, np.degrees(np.arctan(.52/.75)), delta=2)
                        else:
                            self.assertIsNone(heading)

    def test_dawn_to_snow_night_keeps_channel_angle(self):
        colors = {
            "grass": ((74, 152, 121), (42, 170, 201)),
            "night": ((97, 207, 80), (63, 141, 85)),
            "snow": ((94, 193, 103), (105, 118, 236)),
            "grey": ((68, 76, 77), (110, 52, 166)),
            "dusk": ((30, 166, 63), (46, 128, 91)),
        }
        for slope in (0, .2, -.2):
            for name, pair in colors.items():
                base = marked_straight(*pair, slope)
                for gain in GAINS:
                    with self.subTest(name=name, slope=slope, gain=gain):
                        image = cv2.convertScaleAbs(base, alpha=gain)
                        corner, edge, front = farm.bank_view(image)
                        self.assertFalse(corner)
                        self.assertTrue(farm._channel_visible(edge, front))
                        heading = farm.grass_bank_angle(image)
                        if heading is None:
                            heading = farm.bank_angle(image)
                        self.assertAlmostEqual(heading, -np.degrees(np.arctan(slope/.75)), delta=2)

    def test_green_on_green_straight_with_marker_and_only_luminance_step(self):
        for slope in (0, .2, -.2):
            base = marked_straight((64, 121, 90), (64, 121, 99), slope)
            for gain in GAINS:
                with self.subTest(slope=slope, gain=gain):
                    image = cv2.convertScaleAbs(base, alpha=gain)
                    self.assertFalse(farm.bank_view(image)[0])
                    self.assertFalse(farm.bank_view(image, stalled=True)[0])

    def test_dark_pool_needs_foreground_snow_and_continuous_water(self):
        original = cv2.resize(photo(16), (320, 200))
        for gain in (.55, .65, .75):
            image = cv2.convertScaleAbs(original, alpha=gain)
            corner, edge, front = farm.bank_view(image)
            self.assertFalse(corner)
            self.assertTrue(farm._channel_visible(edge, front))
        for obstacle in ("no snow", "wall"):
            hsv = np.full((200, 320, 3), (68, 76, 44), np.uint8)
            if obstacle == "wall":
                hsv[111:] = (110, 52, 116)
                hsv[:, 150:171] = (110, 52, 116)
            wet, bank = farm._shore_masks(hsv)
            self.assertIsNone(bank)
            self.assertEqual(cv2.countNonZero(wet), 0)

    def test_non_flower_real_waterfall_stays_non_corner(self):
        original = cv2.resize(photo(17), (320, 200))
        for gain in GAINS:
            self.assertFalse(farm.bank_view(cv2.convertScaleAbs(original, alpha=gain))[0])
