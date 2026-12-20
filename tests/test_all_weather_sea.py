"""All-weather (dusk/sunset/night/overcast/NightLight) sea & fish shadow regression tests."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from petit_fish.core.config import load_config
from petit_fish.core.types import Frame
from petit_fish.vision.cast_aim import follow_shadow
from petit_fish.vision.fish_shadow import FishShadowDetector
from petit_fish.vision.pier import inspect_pier


def _make_coast_frame(
    sea_bgr: tuple[int, int, int],
    sand_bgr: tuple[int, int, int],
    fish_bgr: tuple[int, int, int] | None = None,
) -> np.ndarray:
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    # Sea across top 54%, beach across bottom 46%
    img[:390, :] = sea_bgr
    img[390:, :] = sand_bgr
    # Slight smooth depth gradient on sea
    grad = np.linspace(-6, 6, 390, dtype=np.int16)[:, None, None]
    img[:390, :] = np.clip(img[:390, :].astype(np.int16) + grad, 0, 255).astype(np.uint8)
    if fish_bgr is not None:
        cv2.ellipse(img, (640, 235), (26, 11), 0, 0, 360, fish_bgr, -1)
    return img


class TestAllWeatherSea(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = load_config(root=PROJECT_ROOT)
        self.det = FishShadowDetector(self.cfg.fish_shadow, project_root=PROJECT_ROOT)

    def test_dusk_sunset_night_overcast_sea_detected_with_fish(self) -> None:
        # Realistic BGR tuples for Sea, Beach, and Dark Fish Shadow across lighting modes
        cases = [
            ("Day_Cyan",       (148, 142, 42),  (72, 95, 165),  (110, 104, 28)),
            ("Mild_Sunset",    (118, 134, 52),  (58, 92, 192),  (86,  98,  34)),
            ("Strong_Dusk",    (96,  124, 54),  (48, 86, 204),  (68,  88,  34)),
            ("Golden_Sunset",  (80,  126, 56),  (42, 82, 220),  (54,  88,  34)),
            ("NightLight_50",  (82,  114, 44),  (40, 76, 164),  (56,  80,  26)),
            ("Purple_Dusk",    (102, 68,  34),  (52, 44, 122),  (72,  46,  20)),
            ("Overcast_Desat", (135, 132, 82),  (86, 98, 146),  (98,  96,  54)),
            ("Night_Dark",     (84,  68,  20),  (38, 44, 72),   (56,  44,  10)),
            ("Deep_Night",     (58,  44,  14),  (28, 30, 48),   (38,  28,  6)),
        ]
        for name, sea, sand, fish in cases:
            with self.subTest(lighting=name):
                im = _make_coast_frame(sea, sand, fish)
                obs = self.det.extract_coastline(Frame(im))
                self.assertTrue(obs.has_water, f"{name}: sea missed")
                self.assertGreater(obs.water_ratio, 0.20, f"{name}: sea ratio too low")
                res = self.det.detect(Frame(im))
                self.assertTrue(res.hit, f"{name}: fish shadow missed")
                tracked = follow_shadow(Frame(im), res.box.center)
                self.assertIsNotNone(tracked, name)
                self.assertAlmostEqual(tracked[0], 640, delta=5)
                self.assertAlmostEqual(tracked[1], 235, delta=5)

    def test_morning_to_noon_water_changes_during_aim(self):
        # 同一目标经过青绿到蓝色的水面。沿用上一次跟踪坐标，不依赖时钟。
        previous = (400, 172)
        for i, hue in enumerate((91, 85, 82, 83, 87, 93, 96, 99)):
            with self.subTest(hue=hue):
                hsv = np.full((600, 960, 3), (hue, 176, 167), np.uint8)
                hsv[255:] = (26, 137, 178)
                x = 400 + 7*i
                cv2.ellipse(hsv, (x, 172), (22, 11), 20, 0, 360, (hue+2, 159, 88), -1)
                frame = Frame(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))
                r = self.det.detect(frame, patrol_sides=True)
                self.assertTrue(r.hit)
                self.assertAlmostEqual(r.box.center[0], x, delta=5)
                previous = follow_shadow(frame, previous)
                self.assertIsNotNone(previous)
                self.assertAlmostEqual(previous[0], x, delta=5)
                coast = self.det.extract_coastline(frame)
                self.assertTrue(coast.coast_fitted)
                self.assertAlmostEqual(coast.coast_y_center_norm, .425, delta=.025)

    def test_teal_water_glare_and_shallow_grass_do_not_become_fish(self):
        hsv = np.full((600, 960, 3), (83, 168, 172), np.uint8)
        hsv[245:] = (60, 130, 168)
        hsv[275:315, 300:375] = (80, 130, 112)
        cv2.ellipse(hsv, (560, 166), (36, 13), -15, 0, 360, (88, 99, 212), -1)
        frame = Frame(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))
        self.assertFalse(self.det.detect(frame, patrol_sides=True).hit)
        self.assertIsNone(follow_shadow(frame, (560,166)))
        self.assertLess(self.det.extract_coastline(frame).coast_y_center_norm, .43)

    def test_orange_sunset_needs_depth_gradient_not_flat_sand(self):
        hsv = np.full((600, 960, 3), (7, 173, 182), np.uint8)
        hsv[:260] = (6, 139, 135)
        flat = Frame(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))
        self.assertFalse(self.det.extract_coastline(flat).has_water)
        hsv[:260, :, 2] = np.linspace(151, 95, 260, dtype=np.uint8)[:, None]
        coast = Frame(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))
        self.assertTrue(self.det.extract_coastline(coast).has_water)
        self.assertFalse(self.det.detect(coast, patrol_sides=True).hit)

    def test_inland_grass_sand_snow_pine_wood_never_treated_as_sea(self) -> None:
        negatives = [
            ("Day_Grass",      (80,  166, 122)),
            ("Sunset_Grass",   (52,  146, 150)),
            ("Night_Grass",    (45,  78,  54)),
            ("Day_Sand",       (68,  92,  164)),
            ("Sunset_Sand",    (46,  82,  198)),
            ("Snow",           (225, 232, 240)),
            ("Dark_Pine",      (45,  62,  32)),
            ("Dark_Cyan_Pine", (58,  65,  42)),
            ("Wood_Deck",      (105, 155, 204)),
        ]
        for name, color in negatives:
            with self.subTest(terrain=name):
                im = np.full((720, 1280, 3), color, dtype=np.uint8)
                obs = self.det.extract_coastline(Frame(im))
                self.assertFalse(obs.has_water, f"{name}: false positive sea ({obs.water_ratio:.3f})")

    def test_pink_sunset_rippled_sea_detected_without_false_fish(self) -> None:
        # Synthetic pink-sunset rippled sea (R > G > B, strong horizontal wave ripples, S≈75)
        # over a high-saturation reddish sunset beach (S≈150) at bottom.
        img = np.zeros((720, 1280, 3), dtype=np.uint8)
        img[:100, :] = (170, 174, 224)  # flat pink sky
        img[100:440, :] = (118, 130, 178)  # pink-rose dusk sea base
        # Add realistic horizontal water ripple bands across sea
        yy = np.arange(100, 440, dtype=np.float32)[:, None]
        wave = (np.sin(yy * 0.65) * 14.0 + np.sin(yy * 1.45) * 6.0)[:, :, None]
        img[100:440, :] = np.clip(img[100:440, :].astype(np.float32) + wave, 0, 255).astype(np.uint8)
        img[440:, :] = (76, 54, 130)  # high-saturation sunset beach

        obs = self.det.extract_coastline(Frame(img))
        self.assertTrue(obs.has_water, "Pink sunset rippled sea should be detected")
        self.assertGreater(obs.water_ratio, 0.30)
        res_empty = self.det.detect(Frame(img))
        self.assertFalse(res_empty.hit, "Empty pink sunset ripples must not trigger false fish")

        with_fish = img.copy()
        cv2.ellipse(with_fish, (680, 260), (24, 10), 0, 0, 360, (46, 52, 68), -1)
        res_fish = self.det.detect(Frame(with_fish))
        self.assertTrue(res_fish.hit, "Dark fish shadow on pink sunset sea should be detected")
        self.assertIsNotNone(follow_shadow(Frame(with_fish), res_fish.box.center))

    def test_twilight_sea_extends_from_weak_ripples_to_flat_violet_shore(self):
        img = np.full((600, 960, 3), (42, 55, 174), np.uint8)
        img[:306] = (91, 83, 92)
        img[306:353] = (79, 124, 83)
        y, x = np.mgrid[:170, :960]
        waves = 6*np.sin(y*.44 + x*.022)
        img[:170] = np.uint8(waves[:, :, None] + (95, 89, 104))
        blank = Frame(img)
        self.assertFalse(self.det.detect(blank).hit)
        coast = self.det.extract_coastline(blank)
        self.assertGreater(coast.water_ratio, .45)
        self.assertAlmostEqual(coast.coast_y_center_norm, .51, delta=.035)
        self.assertFalse(coast.water_mask[320-coast.roi_offset.y:].any())
        fish = img.copy()
        for x, y in [(365,183), (388,202), (410,185)]:
            cv2.ellipse(fish, (x, y), (9, 5), 16, 0, 360, (58,57,44), -1)
        res = self.det.detect(Frame(fish))
        self.assertTrue(res.hit)
        self.assertEqual(res.detail["best"].label, "shoal")
        self.assertLess(abs(res.box.center[0]-388), 20)

    def test_bronze_water_follows_sloping_bank_below_last_wave(self):
        img = np.full((600, 960, 3), (42, 55, 174), np.uint8)
        y, x = np.mgrid[:600, :960]
        line = 310 - .30*(x-480)
        img[y < line+25] = (68, 114, 73)
        img[y < line] = (55, 58, 74)
        waves = 7*np.sin(y[:150]*.46 + x[:150]*.022)
        img[:150] = np.uint8(waves[:, :, None] + (76, 80, 117))
        coast = self.det.extract_coastline(Frame(img))
        self.assertAlmostEqual(coast.coast_y_center_norm, .51, delta=.035)
        self.assertLess(coast.coast_slope_deg, -13)
        self.assertFalse(self.det.detect(Frame(img)).hit)
        cv2.ellipse(img, (365, 220), (10, 17), 18, 0, 360, (48, 47, 30), -1)
        self.assertTrue(self.det.detect(Frame(img)).hit)
        img[:150] = (55, 58, 74)
        self.assertFalse(self.det.extract_coastline(Frame(img)).has_water)

    def test_flat_violet_ground_and_single_edge_do_not_seed_sea(self):
        img = np.full((600,960,3), (92,84,94), np.uint8)
        img[234:] = (86,78,90)
        img[329:] = (48,76,184)
        self.assertFalse(self.det.extract_coastline(Frame(img)).has_water)

    def test_dusk_water_ripples_not_false_pier(self) -> None:
        # Warm dusk sea with bright wave ripples should not trigger wooden pier bypass
        im = np.full((300, 480, 3), (96, 124, 54), dtype=np.uint8)
        im[200:, :] = (50, 88, 195)
        for y in range(100, 210, 18):
            cv2.line(im, (270, y), (420, y + 6), (110, 155, 108), 2)
        view = inspect_pier(im, True)
        self.assertFalse(view.visible)

    def test_night_sea_bright_cyan_surf_foam_no_false_fish_and_real_shoal_detected(self) -> None:
        # Dark night sea (BGR≈(110, 92, 40) -> H≈97, S≈162, V≈110) with bright lacy cyan surf foam webbing
        # (BGR≈(156, 134, 62) -> H≈96, S≈154, V≈156) enclosing normal dark-sea pockets across y=240..360.
        img = np.zeros((720, 1280, 3), dtype=np.uint8)
        img[:430, :] = (110, 92, 40)
        img[430:, :] = (56, 44, 72)
        # Draw lacy cyan wave-foam ribbons & intersecting foam web enclosing empty dark-sea pockets
        cv2.rectangle(img, (80, 250), (1200, 330), (148, 128, 58), -1)
        for cx in range(150, 1140, 46):
            for cy in (268, 296, 314):
                cv2.ellipse(img, (cx + (cy % 17), cy), (16, 9), 8, 0, 360, (106, 88, 38), -1)
        img[235:345] = cv2.GaussianBlur(img[235:345], (5, 5), 0)

        obs = self.det.extract_coastline(Frame(img))
        self.assertTrue(obs.has_water, "Dark night sea with surf band should still be segmented as water")
        res_empty = self.det.detect(Frame(img), max_y_ratio=1.0)
        self.assertFalse(res_empty.hit, f"Empty dark sea surf foam pockets must not trigger fish: {res_empty.detail}")

        # Real dark 5-fish shoal in the open night sea above the surf band must still be detected cleanly
        with_shoal = img.copy()
        for dx, dy in [(-24, -8), (2, -14), (26, -4), (-14, 14), (16, 12)]:
            cv2.ellipse(with_shoal, (860 + dx, 180 + dy), (9, 5), 15, 0, 360, (74, 62, 24), -1)
        res_shoal = self.det.detect(Frame(with_shoal), max_y_ratio=0.51)
        self.assertTrue(res_shoal.hit, "Real dark night shoal must still be detected")
        self.assertEqual(res_shoal.detail["best"].label, "shoal")
        self.assertLess(abs(res_shoal.detail["best"].center[0] - 860), 40)

        # Real single dark night fish must also be detected cleanly
        with_single = img.copy()
        cv2.ellipse(with_single, (420, 175), (24, 10), -10, 0, 360, (76, 63, 25), -1)
        res_single = self.det.detect(Frame(with_single), max_y_ratio=0.51)
        self.assertTrue(res_single.hit, "Real dark night single fish must still be detected")
        self.assertLess(abs(res_single.detail["best"].center[0] - 420), 30)

    def test_blue_grass_and_wet_sand_at_night_are_not_water(self):
        rng = np.random.default_rng(27)
        for grass, sand in [((93, 116, 36), (65, 46, 63)), ((99, 105, 74), (78, 64, 118))]:
            img = np.full((600, 960, 3), grass, np.uint8)
            img[277:330] = (67, 54, 35)   # 暗蓝过渡带
            img[330:] = sand
            noise = rng.normal(0, 4, (277,960,1))
            img[:277] = np.clip(img[:277] + noise, 0, 255)
            cv2.ellipse(img, (322, 171), (22, 13), 0, 0, 360, (57, 60, 21), -1)
            f = Frame(img)
            self.assertFalse(self.det.detect(f).hit)
            self.assertFalse(self.det.extract_coastline(f).has_water)
            self.assertFalse(self.det.extract_coastline(Frame(img)).has_water)

    def test_dim_fish_against_flat_water_and_grass_reflections(self):
        for sea, shadow in [((115,85,0),(107,69,12)), ((48,39,12),(41,31,9)),
                            ((70,54,22),(61,45,18)), ((112,87,60),(91,68,38))]:
            with self.subTest(sea=sea):
                img = np.full((600,960,3), sea, np.uint8)
                img[295:] = (57,41,60)
                self.assertFalse(self.det.detect(Frame(img)).hit)
                cv2.ellipse(img, (320,185), (21,9), 25, 0, 360, shadow, -1)
                best = self.det.detect(Frame(img)).detail.get("best")
                self.assertIsNotNone(best)
                self.assertLess(abs(best.center[0]-320), 6)
                self.assertEqual(best.label, "fish_shadow")

    def test_night_shore_does_not_expand_into_sand(self):
        img = np.full((600,960,3), (116,86,0), np.uint8)
        img[258:305] = (91,102,9)
        img[305:336] = (183,116,64)
        img[336:] = (64,47,63)
        for x in range(110,820,40):
            cv2.ellipse(img,(x,280),(13,6),0,0,360,(84,81,4),-1)
        frame = Frame(img)
        self.assertFalse(self.det.detect(frame).hit)
        obs = self.det.extract_coastline(frame)
        self.assertTrue(obs.has_water)
        self.assertLess(obs.coast_y_center_norm,.55)
        self.assertEqual(np.count_nonzero(obs.water_mask[350-obs.roi_offset.y:]), 0)

    def test_lumpy_dusk_seagrass_flat_never_treated_as_fishable_sea(self) -> None:
        # Dusk underwater seagrass/grass patch (H≈77, S≈110, V≈126, B-G≈-22, isotropic textured tufts across frame)
        rng = np.random.default_rng(42)
        img = np.full((720, 1280, 3), (102, 125, 72), dtype=np.uint8)
        for _ in range(3600):
            x = int(rng.integers(0, 1280))
            y = int(rng.integers(0, 720))
            color = (84, 106, 62) if rng.random() < 0.45 else (112, 138, 80)
            cv2.ellipse(img, (x, y), (int(rng.integers(5, 13)), int(rng.integers(5, 13))), 0, 0, 360, color, -1)
        obs = self.det.extract_coastline(Frame(img))
        self.assertFalse(obs.has_water, f"Lumpy dusk seagrass must not be classified as open sea ({obs.water_ratio:.3f})")
        res = self.det.detect(Frame(img), max_y_ratio=0.51)
        self.assertFalse(res.hit, "Lumpy dusk seagrass must never produce false fish detections")


if __name__ == "__main__":
    unittest.main()
