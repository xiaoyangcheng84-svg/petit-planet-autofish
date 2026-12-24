"""实机 HUD。按客户区高度换算，图标从屏幕边缘定位，不依赖海水颜色。"""
from enum import Enum
from functools import lru_cache

import cv2
import numpy as np

from petit_fish.core.config import resolve_project_path
from petit_fish.core.types import Frame
from petit_fish.vision.roi import imread_unicode
from petit_fish.vision.snow import snow_float_windows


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


@lru_cache(maxsize=6)
def _rod_scaled(scale: float) -> np.ndarray:
    return cv2.resize(_template("hud_rod"), None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)


_ARC = np.linspace(-np.pi, 0., 25)
_ARC_Y, _ARC_X = np.mgrid[75:80, 55:60].reshape(2, -1, 1)
_REEL_ARCS = tuple(
    (_ARC_Y + np.rint(np.sin(_ARC)*radius).astype(int),
     _ARC_X + np.rint(np.cos(_ARC)*radius).astype(int))
    for radius in (18, 25, 28)
)


def _cropped_action(mask: np.ndarray) -> Hud:
    """右下边缘被裁切时，按同一圆心的亮轮盘、暗槽和外弧复核卷轮。"""
    if cv2.countNonZero(mask[54:, 33:81]) >= 950:
        inner, gap, rim = (np.count_nonzero(mask[y, x], axis=1) for y, x in _REEL_ARCS)
        if np.any((inner >= 20) & (gap <= 9) & (rim >= 13)):
            return Hud.REEL
    # 卷轮消失后只剩杆身上半部。限制位置和匹配分，避免将菜单图标误认成鱼竿。
    rod = _rod_scaled(1.1)[:40]
    score = cv2.matchTemplate(mask[45:, 24:36+rod.shape[1]], rod, cv2.TM_CCOEFF_NORMED)
    return Hud.CAST if score.max() >= .75 else Hud.UNKNOWN


def _resized_rod(frame: Frame) -> Hud:
    """界面缩放后按图标自身宽度估计到右边界的距离，区分持竿和已抛竿。"""
    corner = _light(_corner(frame, -223, 674, 223, 126))
    for scale in (.9, 1.1, .8, 1.2, .72, 1.32):
        tpl = _rod_scaled(scale)
        _, score, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(corner, tpl, cv2.TM_CCOEFF_NORMED))
        if score < .62:
            continue
        right = (corner.shape[1] - x - tpl.shape[1]/2) / scale
        bottom = (corner.shape[0] - y - tpl.shape[0]/2) / scale
        if 33 <= bottom <= 76:
            if 36 <= right <= 79:
                return Hud.CAST
            if 100 <= right <= 152:
                return Hud.READY
    return _cropped_action(corner[-94:, -97:])


_ANGLES = np.arange(24) * (np.pi / 12)
_RING_X = np.rint(np.cos(_ANGLES) * 19).astype(int)
_RING_Y = np.rint(np.sin(_ANGLES) * 19).astype(int)


def _reel_ring(keys: np.ndarray) -> bool:
    """卷轮转动后手柄会移出固定采样框。复核白色外环与空心轮毂。"""
    for x, y in ((121, 36), (126, 41)):
        if np.count_nonzero(keys[y+_RING_Y, x+_RING_X]) < 18:
            continue
        if np.count_nonzero(keys[y-9:y+9, x-9:x+9]) < 190:
            return True
    return False


def classify_hud(frame: Frame) -> Hud:
    # 持竿待机时鱼竿在冲刺图标左侧，抛竿后移到最右侧。拉扯时变成白色卷轮。
    keys = _light(_corner(frame, -184, 708, 178, 79))
    corr = cv2.matchTemplate(keys, _template("hud_rod"), cv2.TM_CCOEFF_NORMED)
    _, score, _, (x, _) = cv2.minMaxLoc(corr)
    if score >= 0.55:
        return Hud.READY if x < 58 else Hud.CAST
    # 卷轮中心有缺口，手柄角度与背景颜色随动画变化；排除右侧打开全白菜单抽屉（如背包/食物栏）的误判。
    disk = keys[20:67, 103:150]
    white = cv2.countNonZero(disk)
    if ((white >= 1060 or (white >= 890 and _reel_ring(keys)))
            and cv2.countNonZero(keys[68:, 112:141]) >= 28
            and cv2.countNonZero(keys[:, :85]) < int(79 * 85 * 0.35)):
        return Hud.REEL
    # 右上关闭、左侧缩放必须同时出现，且中心亮、边缘暗。雪地和任务文字不满足这一组合。
    if _map_icon(frame, -58, 40, 160, 890) and _map_icon(frame, 47, 265, 85, 420):
        return Hud.MAP
    return _resized_rod(frame)


def cast_bite_button(frame: Frame) -> tuple[bool, float]:
    """检测《星布谷地》咬钩时右下角抛竿动作圆盘亮起的 360° 黄绿色高亮环。

    仅在已抛竿槽位定位到鱼竿图标后，以图标中心为基准比较外圈与周边背景，
    兼容不同分辨率、UI 缩放及草地/深海/沙滩等不同底色。
    """
    raw = _corner(frame, -223, 674, 223, 126)
    light = _light(raw)
    best_pose: tuple[float, float, float, float] | None = None
    for scale in (1.0, .9, 1.1, .8, 1.2, .72, 1.32):
        tpl = _rod_scaled(scale) if scale != 1.0 else _template("hud_rod")
        if raw.shape[0] < tpl.shape[0] or raw.shape[1] < tpl.shape[1]:
            continue
        _, score, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(light, tpl, cv2.TM_CCOEFF_NORMED))
        min_score = 0.55 if scale == 1.0 else 0.62
        if score < min_score:
            continue
        right = (raw.shape[1] - x - tpl.shape[1] / 2) / scale
        bottom = (raw.shape[0] - y - tpl.shape[0] / 2) / scale
        if 33 <= bottom <= 76 and 36 <= right <= 79:
            cx = x + tpl.shape[1] / 2
            cy = y + tpl.shape[0] / 2
            if best_pose is None or float(score) > best_pose[3]:
                best_pose = (cx, cy, scale, float(score))
    if best_pose is None:
        return False, 0.0

    cx, cy, scale, _ = best_pose
    ph, pw = raw.shape[:2]
    yy, xx = np.ogrid[:ph, :pw]
    dy = yy - cy
    dx = xx - cx
    dist = np.hypot(dx, dy)
    ring_m = (dist >= 30.0 * scale) & (dist <= 36.0 * scale)
    bg_m = (dist >= 41.5 * scale) & (dist <= 51.0 * scale)
    if np.count_nonzero(ring_m) < 60 or np.count_nonzero(bg_m) < 80:
        return False, 0.0

    raw_f = raw.astype(np.float32)
    bg_bgr = np.median(raw_f[bg_m], axis=0)
    b, g, r = raw_f[:, :, 0], raw_f[:, :, 1], raw_f[:, :, 2]
    db, dg, dr = b - bg_bgr[0], g - bg_bgr[1], r - bg_bgr[2]
    gb = g - b
    bg_gb = float(bg_bgr[1] - bg_bgr[0])
    dgb = gb - bg_gb

    med_dg = float(np.median(dg[ring_m]))
    med_dr = float(np.median(dr[ring_m]))
    med_db = float(np.median(db[ring_m]))
    med_dgb = float(np.median(dgb[ring_m]))
    if med_dg < 18.0 or med_dr < 15.0:
        return False, 0.0
    if not (med_dgb >= 16.0 or (med_dg >= 24.0 and med_dr >= 24.0 and med_dr - med_db >= 16.0)):
        return False, 0.0

    lime_ok = (
        ring_m
        & (gb >= 22.0)
        & (dg >= 15.0)
        & (dr >= 12.0)
        & ((g - r) <= 55.0)
        & ((dgb >= 14.0) | ((dg >= 20.0) & (dr >= 20.0) & (dr - db >= 14.0)))
    )
    ang = np.arctan2(dy, dx)
    sectors_hit = 0
    for k in range(12):
        a0 = -np.pi + k * (2 * np.pi / 12)
        a1 = a0 + 2 * np.pi / 12
        if np.count_nonzero((ang >= a0) & (ang < a1) & lime_ok) >= 3:
            sectors_hit += 1
    if sectors_hit < 10:
        return False, 0.0
    score = min(1.0, 0.72 + 0.02 * sectors_hit + min(0.04, max(0.0, (med_dg - 18.0) / 400.0)))
    return True, round(score, 3)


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


def _z_keys(white: np.ndarray, h_min: float, h_max: float):
    for x, y, w, h, area in cv2.connectedComponentsWithStats(white)[2][1:]:
        if not (h_min <= h <= h_max and .65*h <= w <= 1.38*h and .28*h*w <= area <= .85*h*w):
            continue
        glyph = cv2.resize(white[y:y+h, x:x+w], (9, 9), interpolation=cv2.INTER_AREA)
        diagonal = np.fliplr(glyph)[2:7, 2:7].diagonal().mean()
        if (glyph[:2].mean() > 110 and glyph[-2:].mean() > 110
                and diagonal > max(133, glyph[2:7, 2:7].diagonal().mean()+18)
                and max(glyph[2:4, :3].mean(), glyph[5:7, 6:].mean()) < 116):
            yield x+w/2, y+h/2, float(h)


def empty_meter(frame: Frame) -> bool:
    """用空心的橙红色 0 定位，再按字高查找右下方 Z，兼容不同 UI 比例和偏移。"""
    return _zero_at_key(cv2.cvtColor(_corner(frame, -390, 490, 390, 310), cv2.COLOR_BGR2HSV))


def _zero_at_key(hsv: np.ndarray) -> bool:
    for saturation in (154, 183, 114):
        ink = (cv2.inRange(hsv, (0, saturation, 100), (21, 255, 255))
               | cv2.inRange(hsv, (171, saturation, 100), (179, 255, 255)))
        outlines, tree = cv2.findContours(ink, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if tree is None:
            continue
        for i in np.flatnonzero(tree[0, :, 2] >= 0):
            x, y, w, h = cv2.boundingRect(outlines[i])
            if not (10 <= h <= 38 and .48*h <= w <= .96*h):
                continue
            # 4、6、9 也有孔。0 的中孔应贯穿一半以上字高，且外轮廓两端饱满。
            u, v, a, b = cv2.boundingRect(outlines[tree[0, i, 2]])
            if (abs(u + a/2 - x - w/2) > .15*w or abs(v + b/2 - y - h/2) > .115*h
                    or a < .23*w or b < .56*h or cv2.contourArea(outlines[i]) < .57*w*h):
                continue
            # 实测 Z 中心在 0 右侧约 3.7~4.3 个字高，下方约 1.8~2.1 个字高。
            cx, cy = x+w/2, y+h/2
            roi = hsv[round(cy+.85*h):round(cy+3.1*h), round(cx+2.55*h):round(cx+5.45*h)]
            if not roi.size:
                continue
            white = cv2.inRange(roi, (0, 0, 150), (179, 88, 255))
            if not any(_z_keys(white, .43*h, 1.05*h)):
                continue
            # 仅承认独立的 0。橙色 10、20、00 等多位数不能作为禁用工具的依据。
            row = ink[max(0, y-2):y+h+2, max(0, x-h):x+w+h]
            left = min(x, h)
            neighbors = np.hstack((row[:, :left], row[:, left+w:]))
            if not any(dh >= .65*h and area >= .09*h*h
                       for _, _, _, dh, area in cv2.connectedComponentsWithStats(neighbors)[2][1:]):
                return True
    return False


def _meter_from_key(hsv: np.ndarray) -> bool | None:
    """按 Z 键字高反推力气位置。食物数量在 Z 右侧，不参与判断。"""
    white = cv2.inRange(hsv, (0, 0, 150), (179, 88, 255))
    for x, y, k in _z_keys(white, 7, 23):
        if x < 8*k or y < 4.5*k or y < 103:
            continue
        cap = hsv[round(y-.68*k):round(y+.68*k), round(x-k):round(x+k), 2]
        if (cap < 148).mean() < .34:
            continue
        # 两个实测布局中数字中心分别在键标左上方 (5.6, 2.7) 和 (5.3, 2.5) 个字高。
        patch = hsv[round(y-4.4*k):round(y-.8*k), round(x-7.8*k):round(x-3.45*k)]
        def digit(mask):
            for u, v, w, h, area in cv2.connectedComponentsWithStats(mask)[2][1:]:
                if (1.02*k <= h <= 2.12*k and .25*h <= w <= 1.02*h
                        and .25*w*h <= area <= .95*w*h
                        and .95*k <= u+w/2 <= 3.42*k and .94*k <= v+h/2 <= 2.64*k):
                    return True
            return False

        if digit(cv2.inRange(patch, (0, 0, 175), (179, 68, 255))):
            return False
        for sat in (160, 185, 125):
            ink = (cv2.inRange(patch, (0, sat, 105), (21, 255, 255))
                   | cv2.inRange(patch, (170, sat, 105), (179, 255, 255)))
            if digit(ink):
                return True
    return None


def stamina_warning(frame: Frame) -> bool | None:
    """红色低力气为 True，白色正常为 False，未看到食物槽或无法确认则为 None。"""
    panel = cv2.cvtColor(_corner(frame, -390, 490, 390, 310), cv2.COLOR_BGR2HSV)
    if _zero_at_key(panel):
        return True
    hsv = panel[100:230, 100:265]
    # 固定布局和偏移布局都要求真正的 Z 字形，不能只凭一块白色食物数量或雪花。
    key = cv2.inRange(hsv[78:126, 80:124], (0, 0, 157), (179, 75, 255))
    if not any(abs(x-22) <= 10 for x, _, _ in _z_keys(key, 7, 20)):
        return _meter_from_key(panel)

    # 橙色沙地也能覆盖整个数字区域。只取高饱和字芯，并校验单个数字的位置、大小。
    numbers = hsv[35:85, 10:56]
    def has_digit(mask: np.ndarray) -> bool:
        for x, y, w, h, area in cv2.connectedComponentsWithStats(mask)[2][1:]:
            if (5 <= w <= 23 and 11 <= h <= 28 and 29 <= area <= 335
                    and .25*h <= w <= 1.02*h and .25*w*h <= area <= .95*w*h
                    and 9 <= x + w/2 <= 32 and 15 <= y + h/2 <= 34):
                return True
        return False

    if has_digit(cv2.inRange(numbers, (0, 0, 175), (179, 68, 255))):
        return False
    for saturation in (160, 185, 125):
        mask = (cv2.inRange(numbers, (0, saturation, 117), (18, 255, 255))
                | cv2.inRange(numbers, (170, saturation, 117), (179, 255, 255)))
        if has_digit(mask):
            return True
    return _meter_from_key(panel)


def low_stamina_hud(frame: Frame) -> bool:
    return stamina_warning(frame) is True


_CAST_FLOAT_SCALES = (1.0, .85, .95, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8)


@lru_cache(maxsize=16)
def _cast_float_at(scale: float) -> np.ndarray:
    base = _template("cast_float")
    if abs(scale - 1.0) < 1e-6:
        return base
    return cv2.resize(base, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def cast_marker(frame: Frame) -> tuple[int, int] | None:
    """以浮漂为锚点。扩大横向与近岸纵向搜索窗，兼容角色偏角时的初始落点。

    长按抛竿时镜头会拉近，浮漂图标和落点圈随之放大（实测 1.4~1.6 倍），
    先找亮色浮漂轮廓，再只在轮廓附近验证对应比例的模板，避免拿草地上的暗纹作浮漂。
    """
    s = frame.height / 800
    x0 = max(0, frame.width // 2 - round(490*s))
    y0 = round(45*s)
    y1 = min(frame.height, round(575*s))
    region = frame.image[y0:y1, x0:frame.width-x0]
    if region.size == 0 or region.shape[1] < 32*s or region.shape[0] < 38*s:
        return None
    size = (max(32, round(region.shape[1]/s)), max(38, round(region.shape[0]/s)))
    small = cv2.resize(region, size, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    best, pos = .57, None
    for threshold in (182, 157):
        bright = cv2.inRange(gray, threshold, 255)
        bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, np.ones((3,3),np.uint8))
        for x,y,w,h,area in cv2.connectedComponentsWithStats(bright)[2][1:].tolist():
            if not (14 <= w <= 42 and 20 <= h <= 58 and .5*h <= w <= .94*h
                    and .10*w*h <= area <= .80*w*h):
                continue
            x1,y1 = max(0,x-18),max(0,y-18)
            roi = gray[y1:y+h+18,x1:x+w+18]
            for sc in _CAST_FLOAT_SCALES:
                if abs(h-28*sc) > 7:
                    continue
                tpl = _cast_float_at(sc)
                th,tw = tpl.shape
                if th > roi.shape[0] or tw > roi.shape[1]:
                    continue
                corr = cv2.matchTemplate(roi,tpl,cv2.TM_CCOEFF_NORMED)
                _,score,_,(u,v) = cv2.minMaxLoc(corr)
                if score > best:
                    best = score
                    pos = x0+round((x1+u+tw/2)*s), y0+round((y1+v+th/2)*s)
        if pos is not None:
            return pos
    # 雪海的细漂边缘常断成几段，无法通过上面的单连通域检查。
    for box in snow_float_windows(small, gray):
        # 只在补检窗口内压低高光，避免飘过的亮雪花盖过暗漂的轮廓。
        roi = np.minimum(gray[box.y:box.y2, box.x:box.x2], 157)
        for sc in _CAST_FLOAT_SCALES:
            tpl = _cast_float_at(sc)
            th, tw = tpl.shape
            if th > box.h or tw > box.w:
                continue
            corr = cv2.matchTemplate(roi, tpl, cv2.TM_CCOEFF_NORMED)
            _, score, _, (u, v) = cv2.minMaxLoc(corr)
            if score > best:
                best = score
                pos = x0+round((box.x+u+tw/2)*s), y0+round((box.y+v+th/2)*s)
    return pos
