"""同一归一化截图、同一组标注，切换源码目录做离线曝光对照。

从工程根运行 python scripts/compare_light14.py --src src --out light14.json
每个版本单独启动 Python，防止同名模块缓存串用。只读取图片，不启动游戏、窗口或键鼠。
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys

import cv2

ROOT = Path(__file__).resolve().parents[1]
PHOTOS = ROOT / "tests/fixtures/photos"
WIDTH = 960
GAINS = (.75, .85, .93, 1., 1.08, 1.16, 1.25)

# 同 tests/test_photos14.py，(x, y, 命中半径)。坐标小于 1 表示比例，否则为原图像素。
TARGETS = {
    1: [(.71, .42, .05)], 2: [(.582, .364, .05)],
    4: [(.903, .182, .01)], 5: [(.691, .27, .015)],
    7: [(1979, 632, 45), (975, 461, 65)], 8: [(1134, 668, 45)], 9: [(962, 641, 45)],
    10: [(1193, 401, 45)], 11: [(1294, 551, 45)], 12: [(1184, 401, 45)], 13: [(1479, 467, 45)],
    16: [(1578, 410, 22), (753, 722, 22), (700, 775, 22), (633, 692, 22)],
    21: [(1716, 542, .016)], 22: [(1758, 511, .016)],
}
NEGATIVES = {3: ("sea", "river"), 4: ("sea",), 5: ("river",), 6: ("sea", "river"),
             17: ("farm", "walking", "river")}


def scaled(n, image, resized):
    sx, sy = WIDTH/image.shape[1], len(resized)/len(image)
    for x, y, radius in TARGETS.get(n, ()):
        xy = (x*WIDTH, y*len(resized)) if x < 1 else (x*sx, y*sy)
        yield xy, radius*(WIDTH if radius < 1 else sx)


def mode(n):
    if n in (7, 8, 9, 16, 21, 22):
        return "farm"
    return "river" if n == 4 else "sea"


def totals(rows):
    count = Counter()
    for row in rows:
        n = row["photo"]
        if n in TARGETS and n < 21:
            count["positive_frames"] += 1
            count["all_targets_found"] += int(all(row["detected"]))
            count["target_count"] += len(row["detected"])
            count["detected"] += sum(row["detected"])
        if n in TARGETS:
            group = "drops" if n >= 21 else "tracking"
            count[group + "_tries"] += len(row["tracks"])
            count[group + "_near"] += sum(row["tracks"])
            count[group + "_returned"] += sum(d is not None for d in row["track_distance_px"])
        if n in NEGATIVES:
            count["negative_checks"] += len(row["false_positive"])
            count["false_positive"] += sum(row["false_positive"].values())
            count["negative_frames"] += 1
            count["negative_frames_hit"] += int(any(row["false_positive"].values()))
        if n == 4:
            count["walking_04"] += int(row["walking_04"])
    return dict(count)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--src", type=Path, default=ROOT / "src", help="版本目录或其 src 子目录")
    cli.add_argument("--out", type=Path, required=True, help="输出 JSON")
    args = cli.parse_args()
    src = args.src.resolve()
    if (src / "src/petit_fish").is_dir():
        src = src / "src"
    if not (src / "petit_fish").is_dir():
        cli.error(f"找不到源码目录 {src / 'petit_fish'}")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(src))
    cv2.setNumThreads(1)

    import petit_fish
    from petit_fish.core.config import FishShadowConfig
    from petit_fish.core.types import Frame
    from petit_fish.vision.cast_aim import follow_shadow
    from petit_fish.vision.fish_shadow import FishShadowDetector
    from petit_fish.vision.roi import imread_unicode

    if Path(petit_fish.__file__).resolve().parents[1] != src:
        cli.error("导入源码与 --src 不符")
    detector = FishShadowDetector(FishShadowConfig())
    files = {int(p.name[:2]): p for p in (PHOTOS / "codex_01a29d07").glob("*.png")}
    files.update(zip((21, 22), sorted((PHOTOS / "on_error_samples").glob("*action_fail*.png")), strict=True))
    rows = []
    for n in sorted(set(TARGETS) | set(NEGATIVES)):
        original = imread_unicode(files[n])
        h = round(WIDTH*len(original)/original.shape[1])
        resized = cv2.resize(original, (WIDTH, h), interpolation=cv2.INTER_AREA)
        points = list(scaled(n, original, resized))
        for gain in GAINS:
            frame = Frame(cv2.convertScaleAbs(resized, alpha=gain))
            row = {"photo": n, "gain": gain}
            rows.append(row)

            def candidates(which):
                options = {} if which == "sea" else {which: True}
                if (which == "sea" and 3 <= n <= 6) or 7 <= n <= 13:
                    options["max_y_ratio"] = .56
                res = detector.detect(frame, **options)
                if n in (1, 2, 4, 5):
                    return [res.box.center] if res.hit and res.box else []
                return [c.center for c in res.detail.get("candidates", [])]

            if n in TARGETS:
                region = mode(n)
                if n < 21:
                    hits = candidates(region)
                    row["detected"] = [any(math.dist(p, xy) < radius for p in hits) for xy, radius in points]
                    if n == 4:
                        row["walking_04"] = any(math.dist(p, points[0][0]) < .01*WIDTH for p in candidates("walking"))
                row["tracks"], row["track_distance_px"] = [], []
                for xy, radius in points:
                    seed = tuple(round(v) for v in xy)
                    tracked = follow_shadow(frame, seed, river=region != "sea", farm=region == "farm")
                    dist = math.dist(seed, tracked) if tracked is not None else None
                    limit = (.05*h + .01*WIDTH if n in (1, 2) else
                             radius if n >= 21 else .03*WIDTH)
                    row["tracks"].append(dist is not None and dist < limit)
                    row["track_distance_px"].append(round(dist, 2) if dist is not None else None)
            if n in NEGATIVES:
                projection = (1764*WIDTH/original.shape[1], 533*h/len(original))
                row["false_positive"] = {
                    which: any(n != 17 or math.dist(p, projection) <= .045*WIDTH for p in candidates(which))
                    for which in NEGATIVES[n]
                }
    result = {
        "source": src.parent.name, "version": petit_fish.__version__, "opencv": cv2.__version__, "width": WIDTH,
        "method": [
            "先 INTER_AREA 等比缩至 960 宽，再对三通道线性乘增益并截断到 uint8。离线静帧扰动，不代表实机。",
            "01/02/04/05 要求首选中心命中，07–13/16 检查标注附近候选。04 走线另计。07 两处、16 四处。",
            "局部跟踪独立输入人工锁定中心。01/02 半径 0.05H+0.01W，21/22 半径 0.016W，其余统一 0.03W。",
            "21/22 只测已锁定跟踪，不参与检测。returned 为非空返回数，near 为位置符合半径数。",
            "负例按模式计，03/06 海河、04 海、05 河、17 渔场走线及河道仅排除投影邻域。其余区域未完整标注。"
        ],
        "total": totals(rows),
        "by_gain": {str(g): totals(r for r in rows if r["gain"] == g) for g in GAINS},
        "by_photo": {str(n): totals(r for r in rows if r["photo"] == n) for n in sorted(set(TARGETS) | set(NEGATIVES))},
        "rows": rows,
    }
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(result["source"], result["total"], flush=True)


if __name__ == "__main__":
    main()
