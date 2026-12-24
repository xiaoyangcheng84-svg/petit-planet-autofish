"""本地读取运行日志。按文件计数，仿真和实机应分开传入。无第三方依赖。"""
from collections import Counter
from pathlib import Path
import argparse
import json
import re


def summary(path):
    counts, reasons, labels = Counter(), Counter(), Counter()
    starts = []
    with path.open(encoding="utf-8-sig", errors="replace") as stream:
        for line in stream:
            if " [petit_fish.runner] version=" in line:
                starts.append(line.partition(" [petit_fish.runner] ")[2].strip())
            if "target_skip " in line:
                try:
                    row = json.loads(line.split("target_skip ", 1)[1])
                    reason = str(row["reason"])
                    reasons[reason] += 1
                    labels[f"{row.get('mode')}/{row.get('label')}/{reason}"] += 1
                except (KeyError, TypeError, ValueError):
                    counts["invalid_json"] += 1
                continue  # JSON 的 cause 可能重复下一行中的瞄准超时
            if "拖动抛竿" in line:
                counts["casts"] += 1
                match = re.search(r"按住=(\d+)ms", line)
                if "浮漂=None" in line and match and int(match[1]) < 100:
                    counts["no_float_under_100ms"] += 1
            for key, msg in (("catches","确认渔获"), ("skips","抛竿前未确认水中鱼影"),
                             ("drop_5","停步复核连续丢影(5 帧)"), ("aim_timeout","瞄准超时"),
                             ("empty_cast","空抛后收竿，第 1 次"), ("exhausted_stop","已停止钓鱼，请补充食物")):
                if msg in line:
                    counts[key] += 1
    return dict(file=path.name, starts=starts, counts={k:counts[k] for k in (
        "casts","catches","skips","drop_5","aim_timeout","empty_cast","no_float_under_100ms",
        "exhausted_stop","invalid_json")}, target_skip=reasons, groups=labels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path, help="日志目录或单个 .log 文件")
    files = [f for p in parser.parse_args().logs for f in (sorted(p.glob("*.log")) if p.is_dir() else [p])]
    if not files:
        parser.error("没有找到日志")
    print(json.dumps([summary(p) for p in files], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
