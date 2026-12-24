"""用等间隔截帧驱动实机管线，不注册热键，不向系统发送输入。

ffmpeg -i input.mp4 -vf "fps=10,scale=1280:-2:flags=area" -q:v 2 frames/%04d.jpg
python scripts/replay_fishing.py frames --fps 10
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from petit_fish.core.config import load_config
from petit_fish.core.types import Frame
from petit_fish.fishing.runner import FishingSessionRunner
from petit_fish.platform.capture import BaseCapture
from petit_fish.platform.input_ctrl import MockInputController
from petit_fish.vision.roi import imread_unicode
from petit_fish.vision.fishing_hud import classify_hud, Hud
from petit_fish.vision.line_color import read_line


class ReplayClock(BaseCapture):
    def __init__(self, paths: list[Path], fps: float):
        super().__init__("offline")
        self.paths = paths
        self.fps = fps
        self.now = 0.
        self.last = -1
        self.hud = Hud.UNKNOWN
        self.red_frames = []
        self.input_events = []
        self.red_down_at = None
        self.red_taps = []
        self.stop = None

    def perf_counter(self):
        return self.now

    def sleep(self, dt):
        self.now += max(dt, .000001)
        if self.now*self.fps > len(self.paths)+1:
            self.stop()

    def grab(self):
        idx = max(self.last+1, int(self.now*self.fps + 1e-6))
        if idx >= len(self.paths):
            self.stop()
            return None
        self.now = idx/self.fps
        self.last = idx
        image = imread_unicode(self.paths[idx])
        if image is None:
            raise ValueError(self.paths[idx])
        f = Frame(image, self.now, idx, self.name)
        self.hud = classify_hud(f)
        if self.hud == Hud.REEL and read_line(f).color == "red":
            self.red_frames.append(idx)
        return f

    def record(self, op, data):
        self.input_events.append([self.last, op, data, self.hud.name])
        if op == "mouse_down" and self.red_frames and self.red_frames[-1] == self.last:
            self.red_down_at = (self.last, self.now)
        if op == "mouse_up" and self.red_down_at is not None:
            idx, started = self.red_down_at
            self.red_taps.append({"frame": idx, "start_ms": round(started*1000),
                                  "duration_ms": round((self.now-started)*1000)})
            self.red_down_at = None


def replay(folder: Path, fps: float):
    paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
    if not paths or fps <= 0:
        raise ValueError("需要等间隔截帧和正数采样率")
    clock = ReplayClock(paths, fps)
    config = load_config(extra_overrides={"mode": "patrol", "debug": {
        "save_error_frames": False, "save_hit_frames": False, "draw_overlay": False}})
    ctrl = MockInputController(config.input.model_copy(update={"humanize": False}), clock.record)
    runner = FishingSessionRunner(config, custom_capture=clock, custom_input=ctrl, enable_hotkeys=False)
    clock.stop = runner.engine.stop
    with ExitStack() as stack:
        for name in ("fishing.live", "fishing.actions", "navigation.coastline", "pipeline.engine", "platform.input_ctrl"):
            stack.enter_context(patch("petit_fish."+name+".time", clock))
        runner.start(blocking=True)
    stats = runner.context.stats
    events = clock.input_events
    hold = False
    unsafe = []
    red = set(clock.red_frames)
    by_frame = {}
    drags = []
    drag = None
    for idx, op, data, hud in events:
        by_frame.setdefault(idx, []).append(op)
        if op == "mouse_down" and hud == "READY":
            drag = {"down": idx, "moves": 0, "abs_x": 0, "abs_y": 0}
        elif drag is not None and op == "move_relative":
            drag["moves"] += 1
            drag["abs_x"] += abs(data["dx"])
            drag["abs_y"] += abs(data["dy"])
        elif drag is not None and op == "mouse_up":
            drags.append({**drag, "up": idx})
            drag = None
    for idx in range(len(paths)):
        for op in by_frame.get(idx, []):
            if op in ("mouse_down", "mouse_up"):
                hold = op == "mouse_down"
        if idx in red and hold:
            unsafe.append(idx)
    spans = []
    for idx in clock.red_frames:
        if not spans or spans[-1]["end"] < idx-1:
            spans.append({"start": idx, "end": idx, "taps": 0})
        spans[-1]["end"] = idx
    for span in spans:
        span["taps"] = sum(span["start"] <= t["frame"] <= span["end"] for t in clock.red_taps)
    failures = [s for s in spans if (s["end"]-s["start"])/fps >= .6 and s["taps"] == 0]
    return {
        "red_taps": len(clock.red_taps), "tap_events": clock.red_taps, "red_spans": spans,
        "red_spans_without_taps": failures,
        "wrong_tap_length": [t for t in clock.red_taps if t["duration_ms"] != config.tension.red_tap_ms],
        "cast_drags": drags,
        "cast_attempts": sum(op == "mouse_down" and hud == "READY" for _, op, _, hud in events),
        "casts": stats.casts, "bites": stats.bites, "catches": stats.catches,
        "misses": stats.missed_bites, "red_frames": len(red), "held_on_red": unsafe,
        "map_inputs": [e for e in events if e[3] == "MAP" and not e[1].endswith("_up")],
        "buttons_down_after_stop": ctrl.is_button_down(),
        "events": events,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--fps", type=float, default=10.)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = replay(args.folder, args.fps)
    if args.out:
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    print({k:v for k,v in report.items() if k not in ("events", "tap_events")})
    if any(report[k] for k in ("held_on_red", "map_inputs", "buttons_down_after_stop",
                               "wrong_tap_length", "red_spans_without_taps")):
        sys.exit(1)
