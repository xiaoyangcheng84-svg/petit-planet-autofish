"""只用内存帧、模拟窗口和替换后的输入接口复现热键与退出竞态。"""
import gc
import threading
import unittest
import weakref
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from petit_fish.core.config import InputConfig
from petit_fish.core.types import Frame, PixelRect
from petit_fish.fishing import friend_summary as fs
from petit_fish.fishing.runner import FishingSessionRunner
from petit_fish.gui.app import AutoFishGUI
from petit_fish.platform import input_ctrl as ic


def send_input():
    wm = MagicMock()
    wm.config.require_foreground = True
    wm.config.auto_activate = False
    wm.is_foreground.return_value = True
    ctrl = ic.SendInputController(InputConfig(humanize=False), wm, lambda: PixelRect(0, 0, 640, 360))
    ctrl._send = MagicMock()
    ctrl._user32 = MagicMock()
    ctrl._user32.MapVirtualKeyW.return_value = 33
    ctrl._to_abs_coords = lambda x, y: (x, y)
    return ctrl


class SafetyTests(unittest.TestCase):
    def test_f8_never_grabs_or_queues_and_does_not_block_stop(self):
        runner = object.__new__(FishingSessionRunner)
        runner._snapshot_worker = None
        runner._snapshot_lock = threading.Lock()
        runner.capture = MagicMock()
        runner.engine = MagicMock(is_stopped=False)
        runner.input_ctrl = MagicMock()
        runner.archiver = MagicMock()
        runner.event_bus = MagicMock()
        runner.context = SimpleNamespace(last_frame=None)
        runner.capture_snapshot()
        self.assertIsNone(runner._snapshot_worker)
        image = np.full((20, 40, 3), 52, np.uint8)
        runner.context.last_frame = Frame(image)
        writing, release = threading.Event(), threading.Event()

        def save(_tag, _image):
            writing.set()
            release.wait(3.)
            return "manual.png"

        runner.archiver.save_snapshot.side_effect = save
        try:
            runner.capture_snapshot()
            self.assertTrue(writing.wait(2.))
            self.assertTrue(runner._snapshot_worker.is_alive())
            runner.context.last_frame = Frame(np.zeros_like(image))
            runner.capture_snapshot()
            runner.emergency_stop()
            runner.engine.stop.assert_called_once()
            runner.input_ctrl.release_all.assert_called_once()
            runner.capture.grab.assert_not_called()
        finally:
            release.set()
            runner._snapshot_worker.join(2.)
        runner.archiver.save_snapshot.assert_called_once()
        saved = runner.archiver.save_snapshot.call_args.args[1]
        np.testing.assert_array_equal(saved, image)
        self.assertFalse(np.shares_memory(image, saved))
        runner.event_bus.publish.assert_called_once_with("snapshot_saved", path="manual.png")

    def test_exit_registry_does_not_retain_session_cycles(self):
        runner = SimpleNamespace(ctrl=ic.MockInputController())
        runner.ctrl.inhibited = lambda obj=runner: obj is None
        ref = weakref.ref(runner.ctrl)
        self.assertIn(runner.ctrl, ic._controllers)
        del runner
        gc.collect()
        self.assertIsNone(ref())

    def test_blocked_click_does_not_report_success_and_exception_releases(self):
        ctrl = send_input()
        ctrl._wm.is_foreground.return_value = False
        self.assertFalse(ctrl.click(cx=200, cy=150))
        ctrl._send.assert_not_called()
        ctrl._wm.is_foreground.return_value = True
        self.assertFalse(ctrl.click(cx=650, cy=160))
        with patch.object(ic.time, "sleep", side_effect=InterruptedError):
            with self.assertRaises(InterruptedError):
                ctrl.click()
        self.assertFalse(ctrl.is_button_down())
        with patch.object(ic.time, "sleep"):
            self.assertTrue(ctrl.click())

    def test_release_between_move_and_down_cancels_stale_click_on_both_backends(self):
        for ctrl in (send_input(), ic.PostMessageController(InputConfig(), MagicMock())):
            with self.subTest(backend=type(ctrl)), patch.object(ic.win32api, "PostMessage") as post:
                ctrl.move_client = MagicMock(side_effect=lambda *_: ctrl.release_all())
                self.assertFalse(ctrl.click(cx=111, cy=60))
                self.assertFalse(ctrl.is_button_down())
                post.assert_not_called()
                if isinstance(ctrl, ic.SendInputController):
                    ctrl._send.assert_not_called()

    def test_stop_releases_then_blocks_new_press_on_both_backends(self):
        for ctrl in (send_input(), ic.PostMessageController(InputConfig(), MagicMock())):
            with self.subTest(backend=type(ctrl)), patch.object(ic.win32api, "PostMessage") as post:
                sink = ctrl._send if isinstance(ctrl, ic.SendInputController) else post
                ctrl.mouse_down()
                ctrl.key_down("e")
                ctrl.inhibited = lambda: True
                ctrl.release_all()
                ctrl.key_down("e")
                self.assertFalse(ctrl.mouse_down())
                ctrl.mouse_up()
                ctrl.key_up("e")
                self.assertEqual(sink.call_count, 4)
                self.assertFalse(ctrl.is_button_down())
                self.assertFalse(ctrl._pressed_keys)

    def test_f9_cannot_resume_sendinput_in_background_or_after_stop(self):
        runner = object.__new__(FishingSessionRunner)
        runner.engine = MagicMock(is_paused=True, is_stopped=False)
        runner.context = MagicMock()
        runner.config = MagicMock()
        runner.config.window.require_foreground = True
        runner.input_ctrl = send_input()
        runner.input_ctrl._wm.is_foreground.return_value = False
        runner.toggle_pause()
        runner.engine.resume.assert_not_called()
        runner.input_ctrl._wm.is_foreground.return_value = True
        runner.toggle_pause()
        runner.engine.is_stopped = True
        runner.toggle_pause()
        runner.engine.resume.assert_called_once()

    def test_friend_rechecks_pause_generation_and_real_foreground_on_press(self):
        for change in ("pause_resume", "post_background", "send_background", "no_guard", "lost_during_move"):
            with self.subTest(change=change), patch.object(ic.win32api, "PostMessage") as post:
                ctx = MagicMock(is_live=True)
                ctx.is_stopped.return_value = False
                ctx.engine = SimpleNamespace(is_paused=False, _pause_serial=2)
                ctx.focus_guard = None
                ctx.input = ic.MockInputController()
                if change == "post_background":
                    ctx.input = ic.PostMessageController(InputConfig(), MagicMock())
                    ctx.input._wm.is_foreground.return_value = False
                elif change == "send_background":
                    ctx.input = send_input()
                    ctx.input._wm.config.require_foreground = False
                    ctx.input._wm.is_foreground.return_value = False
                    ctx.focus_guard = ctx.input.focus_ready
                elif change != "no_guard":
                    ctx.focus_guard = MagicMock(return_value=True)
                    if change == "lost_during_move":
                        ctx.input.move_client = lambda *_: setattr(ctx.focus_guard, "return_value", False)

                frame = Frame(np.zeros((360, 640, 3), np.uint8))
                geometry = SimpleNamespace(sy=1., roi=lambda f, *_: f.image)

                def fresh():
                    if change == "pause_resume":
                        ctx.engine._pause_serial += 1
                    return frame

                ctx.grab_frame.side_effect = fresh
                handler = fs.FriendSummaryHandler()
                with patch.object(fs, "_candidate", return_value=(geometry, (531, 61))), \
                        patch.object(fs, "_recognized", return_value=True):
                    self.assertTrue(handler.handle(ctx, frame))
                self.assertEqual(handler.attempts, 0)
                post.assert_not_called()
                if isinstance(ctx.input, ic.MockInputController):
                    self.assertFalse(ctx.input.events)
                elif isinstance(ctx.input, ic.SendInputController):
                    ctx.input._send.assert_not_called()

    def test_close_signals_once_waits_and_has_deadline(self):
        for stuck in (False, True):
            app = object.__new__(AutoFishGUI)
            app._closing = False
            app._runner = MagicMock(is_running=True)
            app._close_river_overlay = MagicMock()
            app.root = MagicMock()
            with patch("petit_fish.gui.app.time") as clock:
                clock.monotonic.return_value = 10.
                app._on_close()
                app._on_close()
                app._runner.emergency_stop.assert_called_once()
                app.root.destroy.assert_not_called()
                app.root.after.assert_called_once()
                app._runner.is_running = stuck
                clock.monotonic.return_value = 17. if stuck else 10.1
                app.root.after.call_args.args[1]()
                app.root.destroy.assert_called_once()
