"""手机拍摄的预览画面仍有旧识别框，仅用作中央渔场投影负样本。"""
from pathlib import Path
import unittest

import cv2

from petit_fish.core.config import load_config
from petit_fish.core.types import Frame
from petit_fish.vision.fish_shadow import FishShadowDetector
from petit_fish.vision.fishing_hud import Hud, classify_hud


class NightPreviewRegression(unittest.TestCase):
    def test_all_51_frames_ignore_night_reflection_by_player(self):
        clip = (Path(__file__).resolve().parent / "fixtures/video_evidence" /
                "69041c286e73583669e1c2aeab4b3b28.mp4")
        self.assertTrue(clip.is_file())
        detector = FishShadowDetector(load_config(extra_overrides={"mode": "farm"}).fish_shadow)
        self.addCleanup(cv2.setNumThreads, cv2.getNumThreads())
        cv2.setNumThreads(2)
        video = cv2.VideoCapture(str(clip), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
        self.addCleanup(video.release)
        self.assertTrue(video.isOpened(), "OpenCV 需带 FFmpeg 以解码回放")
        frames = 0
        while True:
            ok, image = video.read()
            if not ok:
                break
            self.assertEqual(image.shape[:2], (720, 1584))
            # 整张桌面没有完整游戏 HUD。不能把右侧半个游戏窗口和左侧面板一并当作游戏。
            self.assertIs(classify_hud(Frame(image)), Hud.UNKNOWN)
            # 从左侧预览四边各让开几像素，覆盖全程轻微手抖。保留人物、投影和旧识别标签，
            # 不用填色或修补原图像素。分别测试停步扫描和走线扫描。
            preview = Frame(image[94:558, 438:1052], frame_id=frames)
            for walking, lower_edge in ((False, .65), (True, .78)):
                result = detector.detect(preview, farm=True, walking=walking, max_y_ratio=lower_edge)
                self.assertFalse(result.hit, (frames, walking, result.detail))
            frames += 1
        self.assertEqual(frames, 51)
