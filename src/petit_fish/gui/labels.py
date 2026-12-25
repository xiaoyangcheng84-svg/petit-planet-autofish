"""界面显示名与配置文件键分离，保留自定义预设和路线的文件名。"""
from pathlib import Path
import re

PROFILES = {"default_1080p": "通用设置（推荐）", "canal_bridge": "运河与桥边",
            "night_hdr": "夜间高亮画面", "route_coast": "沿海路线"}
ROUTES = {"yuanhangxing_coast_loop": "远航星环岛", "coastal_dock_loop": "海岸与码头",
          "starry_canal_bridge": "星光运河", "beacon_homestead_to_pier": "家园到码头"}
FISH = {"all": "所有鱼", "gold_first": "优先钓金边鱼", "gold_only": "只钓金边鱼"}
CAPTURE = {"auto": "自动选择（推荐）", "print_window": "单独读取游戏窗口",
           "bitblt": "读取前台画面", "dxgi": "显卡高速抓取"}
INPUT = {"send_input": "模拟键盘鼠标（推荐）", "post_message": "发送窗口消息"}
LOCATION = {"auto": "自动选择（推荐）", "map_match": "对照地图", "odometry": "按移动距离估算",
            "beacon": "跟随信标"}

STATES = {
    "IDLE": "准备就绪", "PAUSED": "已暂停 · F9 继续", "STOPPED": "已停止",
    "StartRouteSession": "准备路线", "StartSession": "准备钓鱼", "ResumeFishing": "接管钓鱼",
    "StartHookOnly": "准备辅助拉钩", "HookOnlyWait": "等待手动抛竿/咬钩",
    "CheckSpotExhausted": "检查当前钓点", "MarkSpotDryAndMove": "换下一个钓点",
    "RunFullRoute": "按路线移动", "CheckStamina": "检查力气",
    "ScanFishShadow": "寻找鱼影", "WaitForBite": "等待咬钩", "PatrolMoveAndTurn": "沿岸找鱼",
    "HandleSettlement": "确认渔获", "RecoverRecast": "重新抛竿", "WAIT_HUD": "请关闭地图并持竿",
    "REELING": "收线中", "CASTING": "瞄准抛竿", "SEEK_SEA": "转动视角找海", "FACE_SEA": "转向海面",
    "BLOCKED_RETURN": "受阻折返", "PIER_RETURN": "遇桥折返", "RETURN_SEA": "正在靠岸",
    "COAST_SLIDE": "贴岸慢行", "CHECK_SEA": "检查海面", "RECOVER_SEA": "绕开障碍物",
    "SAND_RETURN": "移回湿沙", "SAND_FOLLOW": "沿湿沙巡钓",
    "WAIT_SEA": "请将镜头对准海面", "STEP_SEA": "靠近岸边", "STEP_LAND": "后退调整",
    "COAST_RUN": "沿岸巡逻", "FishReward": "确认渔获", "CaughtPopup": "确认渔获",
}
ZONES = {"white": "白线 · 按住收线", "yellow": "黄线 · 按住收线", "red": "红线 · 短按防断",
         "unknown": "等待看清鱼线", "safe": "正常", "warning": "注意张力", "danger": "松线防断"}

def route_names(paths):
    return {p: ROUTES.get(Path(p).stem, Path(p).stem) for p in paths}


def activity_text(line: str) -> str:
    """窗口里给出当前动作，排障用的原始数据仍保存在日志文件里。"""
    match = re.match(r"^(\d\d:\d\d:\d\d) (?:\[[^\]]+\] )+", line)
    prefix = match[1]+"   " if match else ""
    msg = line[match.end():] if match else line
    if msg.startswith("卷轮 鱼线="):
        zone = msg.split("=",1)[1].split()[0]
        msg = ZONES.get(zone, "正在收线")
    elif msg.startswith("沿岸锁定"):
        msg = "发现" + ("金边鱼" if "gold_fish" in msg else "鱼群" if "shoal" in msg else "鱼影") + "，停步瞄准。"
    elif msg.startswith("沿岸 ") and "海面=" in msg:
        msg = STATES.get(msg.split()[1], "沿岸找鱼")
    elif msg.startswith("看到桥或码头"):
        msg = "前方有桥或码头，沿原路返回。"
    elif msg.startswith("收线结果="):
        msg = "鱼儿已上岸。" if "结果=caught" in msg else "收线结束，未确认钓获。"
    elif msg.startswith("拖动抛竿"):
        msg = "已将浮漂拖向鱼影，等待咬钩。" if "覆盖=True" in msg else "正在调整浮漂位置。"
    elif msg.startswith("抛竿转镜完成"):
        msg = "已把镜头对准鱼影，准备抛竿。"
    elif msg.startswith("检测到咬钩"):
        msg = "鱼咬钩了，立刻提竿收线。"
    elif msg.startswith("空抛后收竿"):
        msg = "刚才没抛中，正在收回鱼竿重试。"
    elif msg.startswith("遇障短步绕行"):
        msg = "前面有点卡住，先往旁边挪开一点。"
    elif msg.startswith("间歇移动"):
        msg = "原地没怎么移动，准备绕开障碍物。"
    elif msg.startswith("连续转镜"):
        msg = "正在调整视角重新找海。"
    elif msg.startswith("节点动作失败"):
        msg = "这次操作未完成，正在重新寻找目标。"
    elif msg.startswith("Pipeline"):
        msg = "已停止，键盘和鼠标已松开。" if "停止" in msg else "正在启动任务。" if "启动" in msg else msg
    return prefix+msg


def overlay_text(label: str) -> str:
    key = label.lstrip("*").split(" ", 1)[0].upper()
    return {"FISH": "鱼影", "GOLD": "金边鱼", "SHOAL": "鱼群", "WATER": "找鱼范围",
            "SMOOTH": "水面", "FLOAT": "浮漂", "BITE": "咬钩", "TARGET": "目标",
            "CAST": "抛竿", "LINE": "鱼线", "HOOK": "鱼钩", "AIM": "瞄准",
            "TENSION": "鱼线张力", "POWER": "抛竿力度"}.get(key, label if not label.isascii() else "识别区域")
