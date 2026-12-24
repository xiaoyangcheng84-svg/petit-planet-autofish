"""仅复算 2026-12-24 交接包日志。运行时指定包含 HANDOVER_CODEX_20261224.md 的目录。"""
import argparse
from collections import Counter
from pathlib import Path
import re


def seconds(line):
    h, m, s = map(int, line[:8].split(":"))
    return h * 3600 + m * 60 + s


def sessions(lines):
    start = None
    for i, line in enumerate(lines):
        if "Pipeline [" not in line:
            continue
        if "启动" in line:
            assert start is None
            start = i
        if "已安全停止" in line:
            assert start is not None
            yield lines[start:i+1]
            start = None
    assert start is None


def casts(lines):
    # 一次“拖动抛竿”至下一次同类记录或会话结束。不会把接管前一竿的渔获跨会话合并。
    for run in sessions(lines):
        markers = [i for i, l in enumerate(run) if "拖动抛竿" in l]
        for i, j in zip(markers, markers[1:]+[len(run)]):
            ms = int(re.search(r"按住=(\d+)ms", run[i])[1])
            yield run[i], ms, "\n".join(run[i:j])


def total(lines):
    text = "\n".join(lines)
    return [text.count(kw) for kw in ("确认渔获", "拖动抛竿", "抛竿前未确认水中鱼影", "停步复核连续丢影(5 帧)",
                                      "瞄准超时", "抛竿距离或朝向扇区受限", "空抛后收竿", "空抛后收竿，第 1 次", "浮漂=None")] + [
        sum(int(ms)<100 for ms in re.findall(r"按住=(\d+)ms", text))]


def review(bundle):
    logs = {p.stem: p.read_text(encoding="utf-8-sig").splitlines() for p in sorted((bundle / "logs").glob("*.log"))}
    report = []
    write = report.append

    def row(name, values):
        write("| " + " | ".join(map(str, [name]+values)) + " |")


    write("# 交接包五份实机日志复算\n")
    write("以下为 1.2.16-5、1.2.18 系列和 1.3-2 的历史记录。1.4 仍待实机验证。按日志本地时间逐行统计，渔获以「确认渔获」为准，含新鱼对话框。"
          "跳过为抛竿前未确认，丢影为停步连续 5 帧，两者分开计。空抛的「收竿动作」含重试，「竿」只计第 1 次收竿。"
          "后两列从拖动抛竿记录取值。不同列可能重叠。\n")
    row("日志", ["确认渔获", "拖动抛竿", "跳过", "丢影", "瞄准超时", "扇区受限", "收竿动作", "空抛竿", "无漂", "<100ms"])
    row("---", ["---:"]*10)
    for name, lines in logs.items():
        values = total(lines)
        assert values[1] == len(list(casts(lines)))
        row(name, values)

    write("\n## 会话时间线\n")
    write("会话时长按 Pipeline 启停相减后求和，扣除了会话间隔，仍含运行中的等待和暂停。文件首尾跨度包含离线间隔，实际垂钓效率需结合会话与暂停信息判断。\n")
    row("日志", ["会话数", "首启", "末停", "合计时长", "各会话确认渔获", "最后确认"])
    row("---", ["---"]*6)
    for name, lines in logs.items():
        runs = list(sessions(lines))
        sec = sum(seconds(sub[-1])-seconds(sub[0]) for sub in runs)
        last = next((l[:8] for l in reversed(lines) if "确认渔获" in l), "无")
        row(name, [len(runs), runs[0][0][:8], runs[-1][-1][:8], f"{sec//3600}:{sec//60%60:02}:{sec%60:02}",
                   "、".join(str(total(r)[0]) for r in runs), last])
    write("\n## 为什么同样的瞄准超时需要分开分析\n")
    river = logs["v1.2.18_20261224"]
    boundary = "05:54:38"
    before = [l for l in river if l[:8] < boundary]
    after = river[len(before):]
    pre, post = total(before), total(after)
    short_catches = [(i+1,l[:8]) for head,ms,group in casts(river)
                     if ms < 100 and "浮漂=None" in head and "确认渔获" in group
                     for i,l in enumerate(river) if head == l]
    ms_after = [ms for l,ms,_ in casts(river) if l[:8] >= boundary]
    assert post[1] == post[8] == post[9] == sum("拖动=0 次" in l for l in after)
    write(f"- v1.2.18 末会话从 03:57:08 开始，单独确认 219 条，前面两次会话另有 8 条。"
          f"截至第 3258 行 05:54:35，全文件合计 {pre[0]} 条，04 时段 {sum(l.startswith('04:') and '确认渔获' in l for l in river)} 条。"
          f"此阶段 {pre[1]} 次拖动抛竿、{pre[4]} 次瞄准超时、{pre[8]} 次无漂、{pre[9]} 次按住不足 100ms。"
          f"其中 {len(short_catches)} 次无漂短按后，同一竿仍有渔获确认，抛竿记录见第 "
          + "、".join(str(i) for i,_ in short_catches) + " 行。")
    write(f"- 第 {len(before)+1} 行 05:54:38 至 08:57:36，{post[1]} 次抛竿全部无漂、零拖动、按住 {min(ms_after)}–{max(ms_after)} ms。"
          f"瞄准超时 {post[4]} 次，交接文档的 974 次少计 {post[4]-974} 次。空抛后收竿 {post[6]} 次，渔获 {post[0]} 条。"
          "截屏可以证实现场为零力气，首次耗尽的精确秒数不能由日志确认。")
    for title, part in [("分界前", before), ("分界后", after)]:
        t = "\n".join(part)
        write(f"- {title} Z 操作 {t.count('按 [Z] 吃食物')} 次，未恢复提示 {t.count('进食后力气数字尚未恢复')} 次，"
              f"恢复提示 {t.count('已确认力气数字恢复正常')} 次。")
    write("- 旧日志没有记录每次进食前后的真实力气值，无法据此将未恢复提示占比 47/62 当作检测误报率。")

    snow = logs["v1.3-2_20261223"]
    events = list(casts(snow))
    timeouts = [(l,ms,group) for l,ms,group in events if "瞄准超时" in group]
    empty = [group for _,_,group in events if "空抛后收竿" in group]
    n1 = sum(ms < 1000 for _,ms,_ in timeouts)
    n3 = sum(ms >= 3000 for _,ms,_ in timeouts)
    write(f"- v1.3-2 的 211 次确认含第 14322、26714 行两次新鱼对话框。"
          f"{len(timeouts)} 次瞄准超时中 {sum('浮漂=None' not in l for l,_,_ in timeouts)} 次有浮漂坐标。"
          f"按住不足 1 秒、1 至不足 3 秒、至少 3 秒分别为 {n1}、{len(timeouts)-n1-n3}、{n3} 次。"
          f"共 {len(empty)} 竿有收竿动作，{sum('瞄准超时' in g for g in empty)} 竿随后报瞄准超时，"
          f"{sum('抛竿距离或朝向扇区受限' in g for g in empty)} 竿报扇区受限。两个 396 统计了不同的事件。")
    skip_labels = Counter()
    for run in sessions(snow):
        lock = None
        for l in run:
            if "沿岸锁定" in l:
                lock = (seconds(l), l.split("沿岸锁定 ")[1].split()[0])
            if "抛竿前未确认水中鱼影" in l:
                skip_labels[lock[1] if lock and 0 <= seconds(l)-lock[0] <= 10 else "未配对"] += 1
            if any(word in l for word in ("抛竿前未确认水中鱼影", "连续丢影", "回正后鱼影离开视野", "拖动抛竿", "节点动作失败")):
                lock = None
    write("- v1.3-2 的 793 次跳过，取 10 秒内最近的沿岸锁定，首个结果或节点失败后清除配对，"
          + "、".join(f"{k} {n} 次" for k,n in skip_labels.most_common())
          + "。这只反映关联，旧日志不能证明鱼游走、遮挡或检测漂移。"
          "v1.2.18-2 仅 45 秒，丢影 2 次、拖动抛竿 1 次，无法据此推断长期比例。")
    write("- 排查零力气须结合空表、提示与多次未恢复的证据。对跳过和空抛分别记录当前标签、末次水域复核、丢影位置、实线圈、时间和退出条件。")
    write("\n## 旧版自适应开关核对\n")
    lineage = bundle / "source/v1.3_river_v1.2.21_lineage"
    original = bundle / "source/v1.2.16_orig"
    config = "src/petit_fish/core/config.py"
    found = [f for root in (lineage, bundle / "patches") for f in root.rglob("*")
             if f.is_file() and f.suffix in {".py", ".patch", ".json", ".md", ".yaml", ".yml", ".toml"}
             and b"river_adaptive" in f.read_bytes()]
    assert not found, found
    assert (lineage / config).read_bytes() == (original / config).read_bytes()
    write("旧支线 v1.3_river_v1.2.21_lineage 的源码、配置及交接补丁未发现 `river_adaptive`，其 `core/config.py` 与 1.2.16 原版逐字节相同。"
          "仅在 `validation_docs/river22` 的验证记录、bench.py、hold.py 和 synthetic.py 中看到说明或引用。"
          "旧 live.py 有海钓转镜阻尼等改动，不能据此认定河鱼自适应开关可用。保留 1.2.16 控竿逻辑。")

    write("\n## 复算方法\n")
    write("在 1.4 源码根目录运行下面的命令，将参数替换为包含交接文档的目录。默认只打印报告。\n")
    write("```powershell\npython -X utf8 scripts/log_review.py \"交接包目录\"\n```")
    return "\n".join(report) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path, help="交接包根目录")
    parser.add_argument("-o", "--output", type=Path, help="可选的 Markdown 输出路径，默认打印到终端")
    args = parser.parse_args()
    if not (args.bundle / "HANDOVER_CODEX_20261224.md").is_file():
        parser.error("请指定包含 HANDOVER_CODEX_20261224.md 的解压目录。")
    text = review(args.bundle)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
