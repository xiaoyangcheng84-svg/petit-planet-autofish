"""一键打包发布脚本：生成图标 -> PyInstaller 构建独立 Windows 软件 -> 组装外部可编辑配置与说明 -> 打包绿色 ZIP。"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
import zipfile

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

from petit_fish import __version__


def copy_tree(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def build_zip(folder: Path, zip_path: Path) -> None:
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for item in sorted(folder.rglob("*")):
            if item.is_file():
                arcname = Path(folder.name) / item.relative_to(folder)
                zf.write(item, arcname.as_posix())


def main() -> int:
    print(f"=== 开始构建 Petit Planet AutoFish v{__version__} 独立 Windows 软件 ===")

    # 使用现有图标，每个版本独立输出，避免覆盖用户的配置、日志和旧版本。
    if not (PROJECT_ROOT / "assets" / "app_icon.ico").exists():
        subprocess.run([sys.executable, str(PROJECT_ROOT / "scripts" / "generate_icon.py")], check=True)
    spec_file = PROJECT_ROOT / "packaging" / "PetitPlanetAutoFish.spec"
    dist_dir = PROJECT_ROOT / "dist"
    build_dir = PROJECT_ROOT / "build" / f"v{__version__}"
    target_dist = dist_dir / f"v{__version__}"
    app_dir = target_dist / "PetitPlanetAutoFish"
    index = 1
    while app_dir.exists():
        index += 1
        target_dist = dist_dir / f"v{__version__}-{index}"
        app_dir = target_dist / "PetitPlanetAutoFish"

    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--distpath",
        str(target_dist),
        "--workpath",
        str(build_dir),
        str(spec_file),
    ]
    print("执行打包命令:", " ".join(cmd))
    subprocess.run(cmd, cwd=str(PROJECT_ROOT), check=True)

    if not (app_dir / "PetitPlanetAutoFish.exe").exists():
        raise RuntimeError("未在 dist/PetitPlanetAutoFish 找到生成的 exe 文件")

    # 3. 同步外置可编辑目录（config / assets / logs / 使用说明 / 管理员启动脚本）
    copy_tree(PROJECT_ROOT / "config", app_dir / "config")
    copy_tree(PROJECT_ROOT / "assets", app_dir / "assets")
    (app_dir / "logs").mkdir(exist_ok=True)
    shutil.copy2(PROJECT_ROOT / "README.md", app_dir / "README.md")
    shutil.copy2(PROJECT_ROOT / "LICENSE", app_dir / "LICENSE")

    # 可执行文件已带 UAC 清单。
    quick_guide = app_dir / "使用必读.txt"
    quick_guide.write_text(
        f"星布谷地 · 沿岸巡钓 v{__version__}\n\n"
        "1. 在海边装备鱼竿，关地图，面朝海面。保留默认的左键钓鱼和键鼠提示。\n"
        "2. 双击 PetitPlanetAutoFish.exe，确认 Windows 权限提示，选「沿海找鱼（推荐）」。\n"
        "3. 选择面海向右或向左，首次可把「钓几条停」设为 1，点击「开始钓鱼」。\n"
        "4. 保持游戏前台。F9 暂停或恢复，F10 停止，F8 抓图，F7 显示调试框。\n"
        "5. 白线与黄线全程持续长按收线，仅红线时松开长按改为短按控张力，连续两帧确认退回黄/白线后恢复长按。只在出现渔获提示时计数。\n"
        "6. 先转镜，再向前迈步回正，按浮漂实际位移调整拖动速度。近岸采用短步，看到木桥、浮码头或成排浮筒时沿原岸折返。\n"
        "   移动过头请调低抛竿拖动灵敏度，太慢请调高（默认 0.58，启动时生效）。\n"
        "7. 请事先在 Z 槽放入食物。检测到低体力数字或抛竿失败时的力气不足提示后，默认自动按 Z 进食。\n"
        "8. 自动领取月卡 / 季卡每日奖励默认开启。出现领取弹窗后点击一次，游戏请保持前台。\n"
        "9. 水色变化会自动适配。巡岸一段时间仍未锁定时，可从日志查看未见鱼影、离岸较远和边角远鱼的帧数。\n"
        "10. 日志位于 logs 目录。地图和未知界面会等待，关闭后自动重新扫描。\n",
        encoding="utf-8-sig",
    )

    # 4. 打包可分发的绿色版 ZIP
    zip_name = f"PetitPlanetAutoFish-v{__version__}-win-x64.zip"
    zip_path = dist_dir / zip_name
    print(f"正在生成绿色发行压缩包: {zip_path} ...")
    build_zip(app_dir, zip_path)

    exe_size_mb = (app_dir / "PetitPlanetAutoFish.exe").stat().st_size / (1024 * 1024)
    zip_size_mb = zip_path.stat().st_size / (1024 * 1024)
    print(f"构建完成！")
    print(f"  独立软件目录 : {app_dir}")
    print(f"  主程序 exe   : {app_dir / 'PetitPlanetAutoFish.exe'} ({exe_size_mb:.2f} MB)")
    print(f"  绿色发行包   : {zip_path} ({zip_size_mb:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
