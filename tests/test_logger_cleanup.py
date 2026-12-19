"""Tests for automatic cleanup of old logs and captured screenshots."""
from __future__ import annotations

from datetime import datetime, timedelta
import os
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from petit_fish.core.logger import DebugFrameArchiver, prune_logs_and_frames


class TestLoggerCleanup(unittest.TestCase):
    def test_prune_by_count_days_and_keep_active_log(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_dir = Path(tmp)
            err = log_dir / "on_error"
            snap = log_dir / "snapshots"
            err.mkdir()
            snap.mkdir()

            now = datetime.now()
            for i in range(6):
                p = err / f"err_{i}.png"
                p.write_bytes(b"x" * 100)
                ts = (now - timedelta(minutes=10 - i)).timestamp()
                os.utime(p, (ts, ts))
            for i in range(5):
                p = snap / f"snap_{i}.png"
                p.write_bytes(b"y" * 100)
                ts = (now - timedelta(minutes=10 - i)).timestamp()
                os.utime(p, (ts, ts))

            old_log = log_dir / "petit_fish_20200101.log"
            old_log.write_text("old", encoding="utf-8")
            old_ts = (now - timedelta(days=30)).timestamp()
            os.utime(old_log, (old_ts, old_ts))

            active_log = log_dir / f"petit_fish_{now.strftime('%Y%m%d')}.log"
            active_log.write_text("active", encoding="utf-8")
            # Even if artificially backdated, keep_log must preserve active log
            os.utime(active_log, (old_ts, old_ts))

            removed = prune_logs_and_frames(
                log_dir,
                max_error_files=3,
                max_snapshot_files=2,
                max_log_days=7,
                max_archive_mb=0,
                keep_log=active_log,
            )
            self.assertEqual(removed, 7)
            self.assertEqual(sorted(p.name for p in err.glob("*.png")), ["err_3.png", "err_4.png", "err_5.png"])
            self.assertEqual(sorted(p.name for p in snap.glob("*.png")), ["snap_3.png", "snap_4.png"])
            self.assertFalse(old_log.exists())
            self.assertTrue(active_log.exists())

    def test_pier_frames_are_bounded_and_respect_capture_switch(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            frames = DebugFrameArchiver(directory, max_error_files=1)
            img = np.zeros((360, 640, 3), np.uint8)
            first = frames.archive_pier("pier", img)
            os.utime(first, (100, 100))
            saved = frames.archive_pier("pontoon", img)
            self.assertFalse(first.exists())
            self.assertEqual(saved.parent, directory / "pier_triggers")
            self.assertTrue(saved.exists())
            frames.save_error = False
            self.assertIsNone(frames.archive_pier("disabled", img))

    def test_archiver_auto_prunes_on_save_and_mb_cap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_dir = Path(tmp)
            arch = DebugFrameArchiver(
                log_dir,
                save_error=True,
                auto_cleanup=True,
                max_error_files=2,
                max_snapshot_files=2,
                max_archive_mb=1,
            )
            img = np.zeros((40, 40, 3), dtype=np.uint8)
            for i in range(4):
                p = arch.archive_error(f"t{i}", img)
                self.assertIsNotNone(p)
                ts = (datetime.now() - timedelta(seconds=10 - i)).timestamp()
                os.utime(p, (ts, ts))
            self.assertLessEqual(len(list((log_dir / "on_error").glob("*.png"))), 2)


if __name__ == "__main__":
    unittest.main()
