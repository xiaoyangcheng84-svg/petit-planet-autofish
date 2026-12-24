"""使用原始图片回放。14/15/18/19 的花和转角详见 test_banks14。"""
from pathlib import Path
import math
import unittest
from unittest.mock import MagicMock

import cv2
import numpy as np

from petit_fish.core.config import FishShadowConfig, load_config
from petit_fish.core.types import FishShadowCandidate, Frame, PixelRect
from petit_fish.fishing import live
from petit_fish.vision.fish_shadow import FishShadowDetector
from petit_fish.vision.cast_aim import follow_shadow, sea_cast_clear
from petit_fish.vision.fishing_hud import classify_hud, Hud
from petit_fish.vision.pond import PondView
from petit_fish.vision.roi import imread_unicode
from petit_fish.vision.snow import dim_sea_bodies

ROOT = Path(__file__).parent / "fixtures/photos"
PHOTOS = ROOT / "codex_01a29d07"


def read(n):
    return imread_unicode(next(PHOTOS.glob(f"{n:02d}_*.png")))


def resize(im, width):
    return cv2.resize(im, (width, round(width*len(im)/im.shape[1])), interpolation=cv2.INTER_AREA)


def hits(result):
    return result.detail.get("candidates", [])


class PhotoTests(unittest.TestCase):
    def setUp(self):
        self.detector = FishShadowDetector(FishShadowConfig())

    def test_dark_snow_contrast_and_no_blind_cast(self):
        for n, x, y in ((1, .71, .42), (2, .582, .364)):
            original = read(n)
            self.assertEqual(classify_hud(Frame(original)), Hud.UNKNOWN)
            for w in (640, 960, 1280, 1920, original.shape[1]):
                with self.subTest(photo=n, width=w):
                    f = Frame(resize(original, w))
                    res = self.detector.detect(f)
                    self.assertTrue(res.hit)
                    pt = res.box.center
                    self.assertLess(math.dist(pt,(x*w, y*f.height)), .05*w)
                    tracked = follow_shadow(f,pt)
                    self.assertIsNotNone(tracked)
                    self.assertLess(math.dist(tracked,pt), .05*f.height+.01*w)
            # 擦除鱼形后周围的水纹、海草、雪花和角色仍在，不应单独触发极暗补检。
            masked = resize(original, 960)
            x0,y0 = round(x*960),round(y*len(masked))
            masked[y0-49:y0+49,x0-60:x0+65] = masked[y0-16:y0+1, x0-100:x0-87].mean(axis=(0,1))
            self.assertFalse(list(dim_sea_bodies(masked, cv2.cvtColor(masked, cv2.COLOR_BGR2HSV))))

    def test_dusk_positives_and_negatives(self):
        for n in (3,4,5,6):
            im = read(n)
            for w in (640, 960, 1280, im.shape[1]):
                f = Frame(resize(im, w))
                with self.subTest(photo=n,width=w):
                    sea = self.detector.detect(f, max_y_ratio=.56)
                    river = self.detector.detect(f, river=True)
                    if n in (3,6):
                        self.assertFalse(sea.hit or river.hit)
                    elif n == 4:
                        self.assertFalse(sea.hit)
                        self.assertTrue(river.hit)
                        for result in (river, self.detector.detect(f,walking=True)):
                            self.assertTrue(result.hit)
                            pt = result.box.center
                            self.assertLess(math.dist(pt, (.903*w, .182*f.height)), .01*w)
                            self.assertFalse(PondView(f.image).line_reachable(pt))
                            self.assertIsNotNone(follow_shadow(f, pt, river=True))
                    else:
                        self.assertFalse(river.hit)
                        self.assertTrue(sea.hit)
                        self.assertLess(math.dist(sea.box.center, (.691*w,.27*f.height)), .015*w)
                        self.assertTrue(sea_cast_clear(f,sea.box.center))
                        self.assertIsNotNone(follow_shadow(f,sea.box.center))

    def test_snow_fish_and_splash_coordinates(self):
        # 原尺寸下核对人工标注的鱼身中心。画面被裁切或空手时仅测视觉，不放宽持竿保护。
        for n, target in [(7,(1979,632)), (8,(1134,668)), (9,(962,641)), (10,(1193,401)),
                          (11,(1294,551)), (12,(1184,401)), (13,(1479,467))]:
            f = Frame(read(n))
            farm = n < 10
            result = self.detector.detect(f,farm=farm,max_y_ratio=.56)
            with self.subTest(photo=n):
                candidates = hits(result)
                self.assertTrue(any(math.dist(c.center,target)<45 for c in candidates))
                if n == 7:
                    self.assertTrue(any(math.dist(c.center,(975,461))<65 for c in candidates))
                if n == 8:
                    self.assertLessEqual(result.box.y2, .44*f.height + 2)
                if not farm:
                    self.assertEqual(len(candidates), 1)
                    self.assertEqual(candidates[0].label, "sea_snow")
                self.assertIsNotNone(follow_shadow(f,target,river=farm,farm=farm))

    def test_grey_water_and_waterfall_projection(self):
        grey = hits(self.detector.detect(Frame(read(16)),farm=True))
        for point in [(1578,410),(753,722),(700,775),(633,692)]:
            self.assertTrue(any(math.dist(point,c.center)<22 for c in grey))
        im = read(17)
        for w in (960,1280,1920,im.shape[1]):
            f = Frame(resize(im,w))
            projection = (1764*w/im.shape[1],533*f.height/len(im))
            for kw in (dict(farm=True),dict(walking=True),dict(river=True)):
                for c in hits(self.detector.detect(f,**kw)):
                    self.assertGreater(math.dist(c.center,projection),.045*w)

    def test_preview_before_cast(self):
        # 原图是程序窗口，按交接回测脚本提取真实预览客户区。
        f = Frame(read(20)[9:625,87:1073].copy())
        ctx = MagicMock(config=load_config(extra_overrides={"mode":"farm"}))
        ctx.wait_interruptible.return_value = True
        ctx.is_stopped.return_value = False
        ctx.grab_frame.return_value = ctx.last_frame = f
        ctx.fish_detector = self.detector
        for x,y in [(589,303),(590,306),(587,300),(583,305),(599,302),(578,294)]:
            ctx.target_fish = FishShadowCandidate(PixelRect(x-25,y-25,50,50), .88,label="river_blue")
            result = live.verify_cast_target(ctx,(x,y))
            self.assertIsNotNone(result)
            self.assertLess(math.dist(result,(589,303)),6)

    def test_two_drops_local_tracking(self):
        for path,target in zip(sorted((ROOT/"on_error_samples").glob("*action_fail*.png")),
                               [(1716,542),(1758,511)],strict=True):
            im = imread_unicode(path)
            for width in (640,960,1280,2560):
                f = Frame(resize(im,width))
                pos = tuple(round(v*width/2560) for v in target)
                tracked = follow_shadow(f,pos,river=True,farm=True)
                self.assertIsNotNone(tracked)
                self.assertLess(math.dist(tracked,pos),.016*width)

    def test_weather_alternation_and_no_retained_target(self):
        # 同一检测器逐帧更换场景，不能从上一帧继承候选。
        cases = []
        for water, fish in [((74,139,156),(94,185,92)), ((29,154,68),(9,59,40)),
                            ((98,211,68),(106,225,46)), ((92,170,121),(98,210,104))]:
            a = np.full((600,960,3), (39,188,189), np.uint8)
            a[70:350] = water
            for exists in (False,True):
                if exists:
                    cv2.ellipse(a,(341,208),(25,11),13,0,360,fish,-1)
                cases.append((cv2.cvtColor(a,cv2.COLOR_HSV2BGR),True,exists))
        for n in (11,3,13,6):
            cases.append((resize(read(n),960),False,n in (11,13)))
        for seq in (cases,cases[::-1],cases):
            for image,farm,expected in seq:
                self.assertEqual(self.detector.detect(Frame(image),farm=farm).hit,expected)
