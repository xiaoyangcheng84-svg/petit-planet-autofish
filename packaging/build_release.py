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
            if item.is_file() and item.relative_to(folder).parts[0] != "logs":
                arcname = Path(folder.name) / item.relative_to(folder)
                zf.write(item, arcname.as_posix())


def main() -> int:
    # PyInstaller 会跳过语法错误的模块，先阻止这类包进入发行目录。
    for module in (SRC_DIR / "petit_fish").rglob("*.py"):
        compile(module.read_bytes(), str(module), "exec")
    print(f"=== 开始构建 Petit Planet AutoFish 自动钓鱼与做菜 V{__version__} ===")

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

    # 3. 同步外置可编辑目录（config / assets / logs / 使用说明）
    copy_tree(PROJECT_ROOT / "config", app_dir / "config")
    copy_tree(PROJECT_ROOT / "assets", app_dir / "assets")
    (app_dir / "logs").mkdir(exist_ok=True)
    shutil.copy2(PROJECT_ROOT / "README.md", app_dir / "README.md")
    shutil.copy2(PROJECT_ROOT / "LICENSE", app_dir / "LICENSE")
    shutil.copy2(PROJECT_ROOT / "packaging" / "中央渔场地图.png", app_dir / "中央渔场地图.png")

    from petit_fish.cooking.vision import load_ui_templates
    load_ui_templates(app_dir / "assets" / "cooking")
    if len(list((app_dir/"assets/cooking/dishes").glob("dish_*_tpl.png"))) < 12:
        raise RuntimeError("做菜模板不完整")
    for bat in app_dir.rglob("*.bat"):
        data = bat.read_bytes()
        rest = data.replace(b"\r\n", b"")
        if not data.isascii() or b"\n" in rest or b"\r" in rest:
            raise RuntimeError(f"启动器必须为 ASCII 和 CRLF {bat}")
    # 主程序清单要求管理员权限。
    quick_guide = app_dir / "使用必读.txt"
    quick_guide.write_text(
        f"星布谷地 · 自动钓鱼与做菜 V{__version__}\n\n"
        "完整解压后运行 PetitPlanetAutoFish.exe。可在常用设置查看中央渔场地图，也可直接打开同目录的 PNG。\n"
        "按 F9 时游戏顶部会短暂提示当前模式与暂停或继续状态。F10 停止。\n"
        "两个任务互斥。启动时会请求管理员权限，请在 Windows 提示中选择「是」。\n"
        "做菜先打开游戏菜谱分类，进入自动做菜页，选菜并设置轮数和份数。建议先试 1 轮 1 份，MAX 会按最大份数制作。\n"
        "轮数填 0 连续做菜。自动跳过过场会按 Esc，物品页、完美烹饪和奇迹盛宴自动连点继续，多页只计一轮。\n"
        "食材不足或无法确认上一轮时会停止。静止超时可查看 logs/cook_debug。\n"
        "请在 Z 槽备好食物。持续确认力气为零且连续三次进食失败会停止。遇好友互动总结仅复核右上角关闭键。\n"
        "黄昏时会自动适应河水和海面的颜色变化，无需切换时段或调色。\n"
        "中央渔场遇到码头会保持渔场模式。海钓请先停止，再手动选择「沿海找鱼」。沿海模式仍会在前方码头折返。\n"
        "自动进食每轮只按一次 Z。出现「继续食用」时会点取消，60 秒内暂停进食。\n\n"
        "【仅辅助拉鱼钩】\n"
        "在常用设置中选择「仅辅助拉鱼钩」，点击「开始辅助拉钩」。\n"
        "角色移动、转镜头和抛竿均由手动完成；程序仅在监测到咬钩或出现卷轮时自动提竿、控红线收线并统计渔获。\n"
        "河鱼和海鱼均可使用（红线防断采用偏稳妥参数）；等待手动抛竿期间不会自动收竿、不计空竿也不刷超时截图。\n\n"
        "【走线模式】\n"
        "水边铺好连续的白色直线。退出布置界面，拿好鱼竿，站在要走的那条线上，镜头沿线向前。\n"
        "选择「走线模式」，点击「开始走线钓鱼」。两条线并排时跟随离人物最近的一条。\n"
        "行进时逐帧检查前方和两侧鱼影。连续确认可达目标后停步转镜，远鱼或隔着宽草地时继续走线。\n"
        "左右直角弯请保留相连的横段。走到弯头后自动左转或右转 90°，连续确认直线到头才折返。\n"
        "预览中黄色点线为当前白线，FISH 为鱼影，TRACK 为跟踪目标。持续丢线会停步，重新对准后再开始。\n\n"
        "【中央渔场巡钓 · 默认】\n"
        "绕障后偏到花坛边时会先找回白线再找鱼。连续受阻时自动松键等待并复查。保持游戏在前台，巡钓期间会定期刷新系统和显示器空闲计时。\n"
        "适配中央为方形平台、四周为封闭水道的渔场。在平台任一岸段拿好鱼竿，关地图，面向鱼塘。\n"
        "点击「开始渔场巡钓」，向右横移，见鱼停钓，过角右转。无需导图和校准。F9 暂停或继续，F10 停止。\n"
        "水草颜色接近时，可在弯心正对的对岸边缘种一丛红花，露出茎叶。花尽量靠近画面上方中间。雪夜到达拐角时，右上方的花也可辅助判断。直岸不要种相同的花。\n"
        "推荐点「查看地图和推荐起点」，站在中央平台下方直岸偏右，面向下方水塘，起步向图左侧巡钓。确认到角就转，无需走满步数。\n"
        "经过隔堤时会斜看两侧墙根。近鱼被挡住时会尝试转镜，看不清就跳过。等待咬钩上限 12 秒。\n\n"
        "【其他河鱼岸线 · 可选】\n"
        "工具 → 自建渔场 · 新建河鱼岸线。导入俯视地图，沿可行走的岸边画线，见鱼会自动停步。\n"
        "绕池走选环线内侧，站在中央平台朝外钓选环线外侧，开放岸线选往返或单程。右键线段标高岸。\n"
        "可导入其他截图，修改路线名另存。勾选不开图时按原图像素/秒估算，可能漂移，走过头调高走速。\n"
        "滚轮放大，右键拖图，左键拖点，Shift 加点击插点。右键路点可设起点或标记按空格下台阶。\n"
        "核对地图键，保存后站在绿色 1 号点持竿面向水面，点击“已站好，开始”。\n"
        "开局让镜头正对水面，第一段岸线横穿画面。绿箭头为实测位置，蓝箭头为估算位置。\n\n"
        "【海岸巡钓】\n"
        "1. 在海边装备鱼竿，关地图，面朝海面。保留默认的左键钓鱼和键鼠提示。\n"
        "2. 双击 PetitPlanetAutoFish.exe，选「沿海找鱼」。\n"
        "   默认开启「沿干湿沙滩分界线纠偏」。预览的黄色虚线标记识别位置。切换开关后下次启动钓鱼生效。\n"
        "   沙草交界的急弯会短移转镜，前方码头和连续绕行失败仍会折返。\n"
        "3. 选择面海向右或向左，建议先设最大钓获数为 1，点击启动寻路钓鱼。\n"
        "4. 保持游戏前台。F9 暂停或恢复，F10 停止，F8 抓图。识别标记只在主窗口预览中显示。\n"
        "5. 白线和黄线长按，见红松手后快速短点。红线持续时放慢，连续两帧回黄或白后恢复长按。\n"
        "6. 先转镜，再向前迈步回正，按浮漂实际位移调整拖动速度。近岸采用短步，看到木桥、浮码头或成排浮筒时沿原岸折返。\n"
        "   移动过头请调低抛竿拖动灵敏度，太慢请调高（默认 0.58，启动时生效）。\n"
        "7. 请事先在 Z 槽放入食物。检测到低体力数字或抛竿失败时的力气不足提示后，默认自动按 Z 进食。\n"
        "8. 自动领取月卡 / 季卡每日奖励默认开启。出现领取弹窗后点击一次，游戏请保持前台。\n"
        "9. 寻海时会限制转镜次数。显示“已停转，请对准海面”时已松键，手动将镜头对准海面后可自动继续。\n"
        "10. 日志位于 logs 目录。地图和未知界面会等待，关闭后自动重新扫描。\n",
        encoding="utf-8-sig",
    )

    # 普通权限的构建进程不能直接创建 requireAdministrator 子进程。
    import ctypes
    import pefile
    import tempfile
    import xml.etree.ElementTree as ET
    exe = app_dir / "PetitPlanetAutoFish.exe"
    with pefile.PE(str(exe)) as pe:
        resource = next(r for r in pe.DIRECTORY_ENTRY_RESOURCE.entries if r.id == 24)
        data = resource.directory.entries[0].directory.entries[0].data.struct
        root = ET.fromstring(pe.get_data(data.OffsetToData, data.Size))
        level = root.find(".//{*}requestedExecutionLevel")
        if level is None or level.get("level") != "requireAdministrator":
            raise RuntimeError("管理员权限清单校验失败")
    if ctypes.windll.shell32.IsUserAnAdmin():
        with tempfile.TemporaryDirectory() as cwd:
            subprocess.run([str(exe), "--smoke-gui"], cwd=cwd, check=True, timeout=120)
        print("Windows GUI 和内置 RapidOCR 自检通过")
    else:
        print("管理员权限清单校验通过。当前构建进程为普通权限，未启动提权版 GUI。")
    # 4. 打包可分发的绿色版 ZIP
    zip_name = f"PetitPlanetAutoFish-V{__version__}-win-x64.zip"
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
