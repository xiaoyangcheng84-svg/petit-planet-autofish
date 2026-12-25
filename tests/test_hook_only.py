"""仅辅助拉鱼钩模式单元测试。"""

from __future__ import annotations

from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import petit_fish
from petit_fish.core.config import load_config
from petit_fish.core.events import EventBus
from petit_fish.core.types import FishingMode, Frame, RecognitionResult
from petit_fish.fishing.actions import (
    FishingContext,
    HookOnlyWaitRecognizer,
    build_fishing_registry,
)
from petit_fish.fishing.runner import FishingSessionRunner
from petit_fish.gui.dashboard import HINT, LABEL_TO_MODE, MODE_TO_LABEL
from petit_fish.gui.labels import STATES
from petit_fish.pipeline.engine import PipelineEngine
from petit_fish.pipeline.schema import PipelineSpec
from petit_fish.platform.input_ctrl import MockInputController
from petit_fish.vision.fishing_hud import Hud


class HookOnlyModeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = load_config(
            extra_overrides={
                "mode": FishingMode.HOOK_ONLY.value,
                "pipeline_path": "assets/pipelines/fishing_hook_only.json",
                "input": {"backend": "send_input"},
            },
            root=ROOT,
        )
        self.archiver = MagicMock()
        self.capture = MagicMock()
        self.input_ctrl = MockInputController()
        self.ctx = FishingContext(
            config=self.cfg,
            capture=self.capture,
            input_ctrl=self.input_ctrl,
            event_bus=EventBus(),
            archiver=self.archiver,
            project_root=ROOT,
        )
        self.ctx.is_live = True

    def _frame(self) -> Frame:
        return Frame(np.zeros((200, 320, 3), np.uint8), timestamp=10.0)

    def test_version_and_gui_labels(self) -> None:
        self.assertEqual(petit_fish.__version__, "超级拼装1.1")
        self.assertEqual(LABEL_TO_MODE["仅辅助拉鱼钩"], "hook_only")
        self.assertEqual(MODE_TO_LABEL["hook_only"], "仅辅助拉鱼钩")
        self.assertIn("HookOnlyWait", STATES)
        self.assertIn("不移动", HINT["hook_only"])

    def test_pipeline_loads_and_components_registered(self) -> None:
        spec = PipelineSpec.from_file(ROOT / "assets/pipelines/fishing_hook_only.json")
        reg = build_fishing_registry()
        self.assertEqual(spec.entry, "StartHookOnly")
        self.assertIn("HookOnlyWait", spec.nodes)
        self.assertNotIn("ScanFishShadow", spec.nodes)
        self.assertNotIn("RecoverRecast", spec.nodes)
        for node in spec.nodes.values():
            if node.recognition == "Custom":
                self.assertIsNotNone(reg.get_recognition(node.custom_recognition))
            if node.action == "Custom":
                self.assertIsNotNone(reg.get_action(node.custom_action))

    def test_runner_selects_hook_only_pipeline_by_mode(self) -> None:
        cfg = load_config(
            extra_overrides={
                "mode": FishingMode.HOOK_ONLY.value,
                "pipeline_path": "assets/pipelines/fishing_fixed.json",
                "input": {"backend": "mock"},
            },
            root=ROOT,
        )
        runner = FishingSessionRunner(
            cfg,
            project_root=ROOT,
            custom_capture=self.capture,
            custom_input=self.input_ctrl,
            enable_hotkeys=False,
        )
        self.assertEqual(runner.pipeline_spec.name, "PetitPlanet_HookOnlyAssist")

    def test_wait_recognizer_idle_reel_and_bite(self) -> None:
        reco = HookOnlyWaitRecognizer()
        frame = self._frame()
        no_bite = RecognitionResult(False, algorithm="NoBite")
        bite = RecognitionResult(True, score=0.9, algorithm="HookBubble")

        with patch("petit_fish.fishing.actions.classify_hud", return_value=Hud.READY), \
                patch("petit_fish.fishing.actions.BiteFusionRecognizer._detect_live_bite", return_value=no_bite):
            res = reco.analyze(self.ctx, frame, {})
            self.assertFalse(res.hit)
            self.assertEqual(self.ctx.stats.missed_bites, 0)

        with patch("petit_fish.fishing.actions.classify_hud", return_value=Hud.REEL):
            res = reco.analyze(self.ctx, frame, {})
            self.assertTrue(res.hit)
            self.assertEqual(res.algorithm, "REEL")

        with patch("petit_fish.fishing.actions.classify_hud", return_value=Hud.CAST), \
                patch("petit_fish.fishing.actions.BiteFusionRecognizer._detect_live_bite", return_value=bite):
            res = reco.analyze(self.ctx, frame, {})
            self.assertTrue(res.hit)
            self.assertEqual(res.algorithm, "HookBubble")

        with patch("petit_fish.fishing.actions.classify_hud", return_value=Hud.READY), \
                patch("petit_fish.fishing.actions.BiteFusionRecognizer._detect_live_bite", return_value=bite):
            res = reco.analyze(self.ctx, frame, {})
            self.assertTrue(res.hit)

    def test_engine_does_not_archive_error_on_hook_only_timeout(self) -> None:
        spec = PipelineSpec.from_file(ROOT / "assets/pipelines/fishing_hook_only.json")
        spec.nodes["HookOnlyWait"].timeout_ms = 20
        spec.nodes["HookOnlyWait"].rate_limit_ms = 5
        spec.nodes["StartHookOnly"].post_delay_ms = 0
        spec.nodes["StartHookOnly"].next = ["HookOnlyWait"]
        reg = build_fishing_registry()
        engine = PipelineEngine(spec, reg, self.ctx, project_root=ROOT)
        self.capture.grab.side_effect = lambda: self._frame()
        calls = {"n": 0}

        def stop_after_two(_sec: float) -> bool:
            calls["n"] += 1
            if calls["n"] >= 6:
                engine.stop()
                return False
            return True

        with patch("petit_fish.fishing.actions.classify_hud", return_value=Hud.READY), \
                patch("petit_fish.fishing.actions.BiteFusionRecognizer._detect_live_bite",
                      return_value=RecognitionResult(False, algorithm="NoBite")), \
                patch.object(engine, "wait_interruptible", side_effect=stop_after_two):
            engine.run()

        self.archiver.archive_error.assert_not_called()
        self.assertEqual(self.ctx.stats.missed_bites, 0)
        self.assertEqual(self.input_ctrl.events, [])


if __name__ == "__main__":
    unittest.main()
