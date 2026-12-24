"""从发行 ZIP 验证 CRC、内容、x64 以及跨工作目录 GUI / OCR 自检。"""
import hashlib
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import zipfile

root = Path(__file__).resolve().parents[1]
archive = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "dist/PetitPlanetAutoFish-V1.4-win-x64.zip"


def require(test, description):
    if not test:
        raise RuntimeError(description)


def digest(file):
    sha = hashlib.sha256()
    with file.open("rb") as source:
        for data in iter(lambda: source.read(1024*1024), b""):
            sha.update(data)
    return sha.hexdigest()


with zipfile.ZipFile(archive) as z, tempfile.TemporaryDirectory(prefix="星布谷地自检 ") as tmp:
    require(z.testzip() is None, "CRC")
    entries = z.namelist()
    require(len(entries) == len(set(n.casefold() for n in entries)), "ZIP 重复条目")
    require(all(n.startswith("PetitPlanetAutoFish/") and ".." not in n.split("/") for n in entries), "ZIP 目录")
    require(not any(n.startswith(("PetitPlanetAutoFish/tests/", "PetitPlanetAutoFish/logs/")) for n in entries), "混入测试或日志")
    bat = [n for n in entries if n.lower().endswith(".bat")]
    for name in bat:
        data = z.read(name)
        remainder = data.replace(b"\r\n", b"")
        require(data.isascii() and b"\n" not in remainder and b"\r" not in remainder, name)
    z.extractall(tmp)
    app = Path(tmp)/"PetitPlanetAutoFish"
    exe = app/"PetitPlanetAutoFish.exe"
    blob = exe.read_bytes()
    offset = struct.unpack_from("<I", blob, 0x3c)[0]
    require(blob[offset:offset+6] == b"PE\0\0\x64\x86", "x64")
    for name in ("README.md", "LICENSE", "config/settings.yaml", "assets/cooking/dishes/dishes.json"):
        require(digest(app/name) == digest(root/name), name)
    require(len(list((app/"assets/cooking/dishes").glob("dish_*_tpl.png"))) == 12, "菜品数量")
    require((app/"使用必读.txt").is_file() and (app/"中央渔场地图.png").is_file(), "说明与地图")
    print(f"CRC OK    x64    entries={len(entries)}    bat={len(bat)}    dishes=12", flush=True)
    print("EXE",digest(exe), flush=True)
    print("ZIP",digest(archive),archive.stat().st_size, flush=True)
    proc = subprocess.run([str(exe), "--smoke-gui"], cwd=tmp, timeout=120)
    crash = app/"logs/crash.log"
    if crash.exists():
        print(crash.read_text("utf8"))
    require(proc.returncode == 0 and not crash.exists(), "运行自检失败")
    print("smoke-gui OK    bundled OCR OK")
