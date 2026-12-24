"""沿海巡钓局部光照回归。只回放画面和巡航指令，不向系统发送输入。"""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import math
import unittest

import cv2
import numpy as np

from petit_fish.core.config import load_config
from petit_fish.core.types import Frame
from petit_fish.navigation.coastline import CoastlineVisualNavigator
from petit_fish.vision.fish_shadow import CoastlineObservation, FishShadowDetector
from petit_fish.vision.pier import PierView, inspect_pier
from petit_fish.vision.roi import imread_unicode
from petit_fish.vision.sand import detect_sand_edge, sand_ahead


PHOTOS = Path(__file__).resolve().parent / "fixtures/photos/codex_01a29d07"


def snow_shore(slope=0., *, tint=0, exposure=1., ground=(142, 98, 87)):
    img = np.full((300, 480, 3), (106, 188, 80), np.uint8)
    yy, xx = np.indices(img.shape[:2])
    boundary = 225 + slope*(xx-240)
    img[yy > boundary-140] = (95, 212, 117)
    img[yy > boundary-44] = (116, 99, 80)
    img[yy > boundary-22] = (110, 105, 142)
    img[yy > boundary] = ground
    img[:, :, 0] = (img[:, :, 0].astype(int) + tint) % 180
    img[:, :, 2] = np.clip(img[:, :, 2]*exposure, 0, 255)
    return cv2.cvtColor(img, cv2.COLOR_HSV2BGR)


class CoastLight14Tests(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config(extra_overrides={"mode": "patrol"})
        self.nav = CoastlineVisualNavigator(SimpleNamespace(config=self.cfg))
        self.view = PierView(0., 0., .52, 0., False, .32)
        self.obs = CoastlineObservation(True, .52, (.53, .32), .49, 0.,
                                        coast_y_left=.50, coast_y_right=.49)

    def test_sunset_and_snow_real_photos_both_directions(self):
        detector = FishShadowDetector(self.cfg.fish_shadow)
        for n in (3, 5, 6, 10, 11, 12, 13):
            image = imread_unicode(next(PHOTOS.glob(f"{n:02d}_*.png")))
            obs = detector.extract_coastline(Frame(image))
            self.assertTrue(obs.has_water, n)
            if n == 10:
                for w in (640, 960, 1280, 1920, 2560):
                    scaled = cv2.resize(image, (w, round(w*len(image)/image.shape[1])),
                                        interpolation=cv2.INTER_AREA)
                    edge = detect_sand_edge(scaled)
                    self.assertEqual(edge.palette, "snow")
                    self.assertAlmostEqual(edge.center, .75, delta=.02)
                    self.assertAlmostEqual(edge.slope_deg, -12, delta=2)
            else:
                self.assertIsNone(detect_sand_edge(image), n)
            for right in (True, False):
                self.assertEqual(sand_ahead(image, right), n == 5 and not right)
                view = inspect_pier(image, right)
                nav = CoastlineVisualNavigator(SimpleNamespace(config=self.cfg), "clockwise" if right else "ccw")
                nav.coast_controls(obs, 10., view, image)
                self.assertIsNone(nav._sand_edge)
                status, dx, side, key = nav.coast_controls(obs, 10.16, view, image)
                self.assertNotEqual(key, "s")
                if n == 10:
                    self.assertEqual((status, side, key), ("SAND_FOLLOW", True, None))
                    self.assertTrue(-42 <= dx < 0)
                else:
                    self.assertIsNone(nav._sand_edge)

    def test_snow_geometry_tracks_small_color_and_exposure_shifts(self):
        for slope in (-.23, 0., .23):
            for tint, light in ((-2, 1.1), (0, 1.), (2, .84)):
                edge = detect_sand_edge(snow_shore(slope, tint=tint, exposure=light))
                self.assertEqual(edge.palette, "snow")
                self.assertAlmostEqual(edge.center, .75, delta=.02)
                self.assertAlmostEqual(edge.slope_deg, math.degrees(math.atan(slope)), delta=2)

    def test_rejects_grass_snow_foam_and_partial_banks(self):
        for ground in ((78, 160, 140), (108, 105, 225), (110, 105, 142)):
            image = snow_shore(ground=ground)
            self.assertIsNone(detect_sand_edge(image))
            image[:, :240] = snow_shore()[:, :240]
            self.assertIsNone(detect_sand_edge(image))
        inland = snow_shore()
        inland[:138] = (56, 140, 50)
        self.assertIsNone(detect_sand_edge(inland))

    def test_only_brightness_change_and_isolated_soil_are_not_evidence(self):
        for hue, sat, value in ((10, 160, 165), (149, 76, 103), (153, 108, 78)):
            img = np.full((300, 480, 3), (99, 188, 124), np.uint8)
            img[140:210] = (hue, sat, round(.52*value))
            img[210:] = (hue, sat, value)
            self.assertIsNone(detect_sand_edge(cv2.cvtColor(img, cv2.COLOR_HSV2BGR)))
        grass = np.full((300, 480, 3), (65, 147, 90), np.uint8)
        grass[172:216, 280:] = (76, 104, 183)
        self.assertFalse(sand_ahead(grass, True))
        grass[216:, 280:] = (76, 104, 183)
        self.assertTrue(sand_ahead(grass, True))
        self.assertFalse(sand_ahead(grass, False))

    def test_no_snow_guidance_on_pier_or_without_matching_coast(self):
        image = snow_shore()
        for obs, view in ((self.obs, replace(self.view, dock=True)),
                          (replace(self.obs, coast_fitted=False), self.view),
                          (replace(self.obs, coast_slope_deg=18), self.view),
                          (replace(self.obs, coast_y_center_norm=.34), self.view)):
            for t in (1., 1.1):
                self.nav.coast_controls(obs, t, view, image)
                self.assertIsNone(self.nav._sand_edge)

    def test_different_palettes_do_not_confirm_each_other(self):
        def beach(wet, dry):
            img = np.full((300, 480, 3), (96, 190, 160), np.uint8)
            img[160:225] = wet
            img[225:] = dry
            return cv2.cvtColor(img, cv2.COLOR_HSV2BGR)
        day = beach((9, 168, 131), (10, 145, 149))
        night = beach((153, 95, 58), (148, 80, 85))
        for i, image in enumerate((day, night, snow_shore()) * 8):
            self.nav.coast_controls(self.obs, 10.+.1*i, self.view, image)
            self.assertIsNone(self.nav._sand_edge)
        self.nav.coast_controls(self.obs, 12.4, self.view, snow_shore())
        self.assertEqual(self.nav._sand_edge.palette, "snow")
