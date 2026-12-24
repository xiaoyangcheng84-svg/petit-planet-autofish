# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller 独立桌面软件打包配置（绿色免安装 onedir 架构，参考 MAA / BetterGI 发行形式）。"""

from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules

PROJECT_ROOT = Path(SPECPATH).resolve().parent
ENTRY_SCRIPT = PROJECT_ROOT / "main.py"
ICON_FILE = PROJECT_ROOT / "assets" / "app_icon.ico"
VERSION_FILE = PROJECT_ROOT / "packaging" / "version_info.txt"

datas = []
binaries = []
hiddenimports = [
    "petit_fish",
    "petit_fish.cli",
    "petit_fish.gui.app",
    "petit_fish.gui.calibrator",
    "petit_fish.gui.overlay",
    "petit_fish.gui.route_editor",
    "petit_fish.navigation",
    "petit_fish.navigation.schema",
    "petit_fish.navigation.localizer",
    "petit_fish.navigation.navigator",
    "petit_fish.navigation.recorder",
    "petit_fish.navigation.coastline",
    "pydantic",
    "pydantic_core",
    "pydantic_core._pydantic_core",
    "yaml",
    "PIL._tkinter_finder",
    "win32api",
    "win32security",
    "win32con",
    "win32gui",
    "win32ui",
    "win32process",
    "pywintypes",
]

# 收集 RapidOCR 模型与配置（若环境已安装）
try:
    datas += collect_data_files("rapidocr_onnxruntime")
    hiddenimports += collect_submodules("rapidocr_onnxruntime")
except Exception:
    pass

# 收集 ONNX Runtime 动态链接库（支持可选 YOLO 模型与 RapidOCR）
try:
    binaries += collect_dynamic_libs("onnxruntime")
    hiddenimports += ["onnxruntime", "onnxruntime.capi._pybind_state"]
except Exception:
    pass

# 把内置图标随只读资源一并打包作为兜底
if ICON_FILE.exists():
    datas.append((str(ICON_FILE), "assets"))

excludes = [
    "matplotlib",
    "scipy",
    "pandas",
    "torch",
    "torchvision",
    "torchaudio",
    "tensorflow",
    "IPython",
    "jupyter",
    "notebook",
    "pytest",
    "sphinx",
    "PyQt5",
    "PyQt6",
    "PySide6",
    "wx",
    "sklearn",
    "cv2.gapi",
]

a = Analysis(
    [str(ENTRY_SCRIPT)],
    pathex=[str(PROJECT_ROOT / "src")],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=1,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="PetitPlanetAutoFish",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    uac_admin=True,  # 由 Windows 在启动主程序前请求管理员权限。
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=str(ICON_FILE) if ICON_FILE.exists() else None,
    version=str(VERSION_FILE) if VERSION_FILE.exists() else None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="PetitPlanetAutoFish",
)
