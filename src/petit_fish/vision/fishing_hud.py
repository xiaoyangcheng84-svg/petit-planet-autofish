"""实机 HUD。按客户区高度换算，图标从屏幕边缘定位，不依赖海水颜色。"""
from enum import Enum
from functools import lru_cache

import cv2
import numpy as np

from petit_fish.core.config import resolve_project_path
from petit_fish.core.types import Frame
from petit_fish.vision.roi import imread_unicode


class Hud(Enum):
    READY = "持竿待机"
    CAST = "已抛竿"
    REEL = "卷轮拉线"
    MAP = "大地图"
    UNKNOWN = "未识别钓鱼界面"


@lru_cache(maxsize=4)
def _template(name: str) -> np.ndarray:
    img = imread_unicode(resolve_project_path(f"assets/templates/{name}.png"))
    if img is None:
        raise FileNotFoundError(f"缺少识别模板 {name}.png")
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def _corner(frame: Frame, x: int, y: int, w: int, h: int) -> np.ndarray:
    """以 800 高为基准。负 x 表示右对齐。"""
    s = frame.height / 800
    x0 = frame.width if x < 0 else 0
    part = frame.image[round(y*s):round((y+h)*s), x0+round(x*s):x0+round((x+w)*s)]
    if not part.size:
        return np.zeros((h, w, 3), np.uint8)
    return cv2.resize(part, (w, h), interpolation=cv2.INTER_AREA)


def _light(img: np.ndarray) -> np.ndarray:
    return cv2.inRange(img, (130, 166, 178), (255, 255, 255))


def _map_icon(frame: Frame, x: int, y: int, minimum: int, maximum: int) -> bool:
    patch = _corner(frame, x-21, y-21, 42, 42)
    mask = _light(patch)
    if not minimum <= cv2.countNonZero(mask) <= maximum:
        return False
    # 限制中心亮度和背景亮度差，避免把连续亮块、地图边缘或单行文字当作按钮。
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    return (cv2.countNonZero(mask[16:26, 16:26]) >= 48
            and np.median(gray[mask == 0]) < 117
            and cv2.countNonZero(mask[5:37, 5:37]) >= minimum)


def classify_hud(frame: Frame) -> Hud:
    # 持竿待机时鱼竿在冲刺图标左侧，抛竿后移到最右侧。拉扯时变成白色卷轮。
    keys = _light(_corner(frame, -184, 708, 178, 79))
    corr = cv2.matchTemplate(keys, _template("hud_rod"), cv2.TM_CCOEFF_NORMED)
    _, score, _, (x, _) = cv2.minMaxLoc(corr)
    if score >= 0.55:
        return Hud.READY if x < 58 else Hud.CAST
    # 卷轮中心有缺口，手柄角度与背景颜色随动画变化；排除右侧打开全白菜单抽屉（如背包/食物栏）的误判。
    disk = keys[20:67, 103:150]
    if (cv2.countNonZero(disk) >= 1060
            and cv2.countNonZero(keys[68:, 112:141]) >= 28
            and cv2.countNonZero(keys[:, :85]) < int(79 * 85 * 0.35)):
        return Hud.REEL
    # 右上关闭、左侧缩放必须同时出现，且中心亮、边缘暗。雪地和任务文字不满足这一组合。
    if _map_icon(frame, -58, 40, 160, 890) and _map_icon(frame, 47, 265, 85, 420):
        return Hud.MAP
    return Hud.UNKNOWN


def catch_banner(frame: Frame) -> bool:
    """左侧鱼名提示。要求同时有圆形彩色图标、白色短文字和深色底。"""
    panel = _corner(frame, 0, 430, 180, 46)
    text = panel[11:34, 73:165]
    letters = cv2.inRange(text, (165, 190, 195), (255, 255, 255))
    bright = cv2.countNonZero(letters)
    if not 110 <= bright <= 860 or np.count_nonzero(letters.any(axis=0)) < 22:
        return False
    icon = cv2.cvtColor(panel[5:40, 26:62], cv2.COLOR_BGR2HSV)
    warm = cv2.inRange(icon, (0, 20, 110), (40, 255, 255))
    return (cv2.countNonZero(warm) > 45 and np.std(icon[:, :, 2]) > 23
            and np.median(text) < 140 and np.mean(_light(panel[:8, 72:155])) < 18)


def low_stamina_hud(frame: Frame) -> bool:
    """检测右下角 Z 食物槽左侧的橙红色低体力告警数字（力气 <= 5 含 0/1/3/5，同时核对下方白色 Z 键标）。"""
    panel = _corner(frame, -290, 590, 165, 130)
    hsv = cv2.cvtColor(panel, cv2.COLOR_BGR2HSV)
    # 左侧体力数字区：高体力(>=6)为纯白数字，低体力(<=5，含 0)变为橙红色数字
    num_hsv = hsv[35:85, 10:56]
    orange_num = ((num_hsv[:, :, 0] <= 18) | (num_hsv[:, :, 0] >= 168)) & (num_hsv[:, :, 1] >= 115) & (num_hsv[:, :, 2] >= 135)
    white_num = (num_hsv[:, :, 1] <= 55) & (num_hsv[:, :, 2] >= 190)
    o_cnt = int(np.count_nonzero(orange_num))
    w_cnt = int(np.count_nonzero(white_num))
    if not (45 <= o_cnt <= 450 and w_cnt < 30):
        return False
    # 核对圆圈正下方的白色 Z 快捷按键图标，排除沙滩/地面橙色杂物误触发
    z_hsv = hsv[92:122, 82:122]
    z_white = (z_hsv[:, :, 1] <= 65) & (z_hsv[:, :, 2] >= 165)
    z_cnt = int(np.count_nonzero(z_white))
    return 18 <= z_cnt <= 320


def cast_marker(frame: Frame) -> tuple[int, int] | None:
    """以浮漂为锚点。扩大横向与近岸纵向搜索窗，兼容角色偏角时的初始落点。"""
    s = frame.height / 800
    x0 = max(0, frame.width // 2 - round(490*s))
    y0 = round(45*s)
    y1 = min(frame.height, round(575*s))
    region = frame.image[y0:y1, x0:frame.width-x0]
    if region.size == 0 or region.shape[1] < 32*s or region.shape[0] < 38*s:
        return None
    size = (max(32, round(region.shape[1]/s)), max(38, round(region.shape[0]/s)))
    gray = cv2.cvtColor(cv2.resize(region, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    corr = cv2.matchTemplate(gray, _template("cast_float"), cv2.TM_CCOEFF_NORMED)
    _, score, _, (x, y) = cv2.minMaxLoc(corr)
    if score < 0.58:
        return None
    return x0 + round((x+15)*s), y0 + round((y+19)*s)
