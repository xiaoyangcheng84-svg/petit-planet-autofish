"""桌面软件与命令行统一启动入口（兼容开发态与 PyInstaller 冻结独立 .exe）。"""

from __future__ import annotations

import ctypes
from datetime import datetime
import os
from pathlib import Path
import sys
import traceback

if not getattr(sys, "frozen", False):
    SRC_DIR = Path(__file__).resolve().parent / "src"
    if str(SRC_DIR) not in sys.path:
        sys.path.insert(0, str(SRC_DIR))

# 在 PyInstaller --windowed 无控制台模式下，安全处理 None 标准输出流，避免库调用 print/flush 报错
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")


def _report_fatal_error(exc: BaseException) -> None:
    tb = traceback.format_exc()
    base = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent
    log_dir = base / "logs"
    try:
        log_dir.mkdir(parents=True, exist_ok=True)
        crash_file = log_dir / "crash.log"
        with crash_file.open("a", encoding="utf-8") as fh:
            fh.write(f"\n=== {datetime.now().isoformat()} ===\n{tb}\n")
        hint = f"\n\n错误日志已保存至:\n{crash_file}"
    except Exception:
        hint = ""

    if sys.platform == "win32" and "--smoke-gui" not in sys.argv:
        try:
            ctypes.windll.user32.MessageBoxW(
                0,
                f"Petit Planet AutoFish 启动或运行发生异常:\n{exc}{hint}",
                "Petit Planet AutoFish 错误",
                0x10,  # MB_ICONERROR
            )
        except Exception:
            pass


def _entry() -> int:
    try:
        from petit_fish.cli import main

        return int(main())
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 0
    except Exception as exc:
        _report_fatal_error(exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(_entry())
