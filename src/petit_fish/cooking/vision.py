"""移植 helper 的 1598 高菜谱、金色外框、滑条和过场检测。所有坐标都在原客户区。"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

from petit_fish.core.config import get_project_root

REF_HEIGHT = 1598.0
ASSETS_DIR = get_project_root() / "assets" / "cooking"


def load_image(path: str | Path) -> np.ndarray:
    """兼容中文路径的 OpenCV BGR 图像读取。"""
    p = Path(path)
    data = np.fromfile(str(p), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"无法读取图像文件: {p}")
    return img


def crop_norm(frame: np.ndarray, roi_norm: tuple[float, float, float, float]) -> tuple[np.ndarray, int, int]:
    H, W = frame.shape[:2]
    x1 = max(0, min(W - 1, int(roi_norm[0] * W)))
    y1 = max(0, min(H - 1, int(roi_norm[1] * H)))
    x2 = max(x1 + 1, min(W, int(roi_norm[2] * W)))
    y2 = max(y1 + 1, min(H, int(roi_norm[3] * H)))
    return frame[y1:y2, x1:x2], x1, y1


def match_template_scaled(
    frame: np.ndarray,
    template: np.ndarray,
    roi_norm: tuple[float, float, float, float] | None = None,
    ref_height: float = REF_HEIGHT,
    scale_factors: tuple[float, ...] = (1.0, 0.96, 1.04),
    gray: bool = False,
) -> tuple[float, tuple[int, int, int, int]]:
    """按窗口高度自动等比缩放的多尺度模板匹配，返回 (score, (x, y, w, h))。"""
    H, W = frame.shape[:2]
    if roi_norm is not None:
        search, ox, oy = crop_norm(frame, roi_norm)
    else:
        search, ox, oy = frame, 0, 0

    if gray:
        search_m = cv2.cvtColor(search, cv2.COLOR_BGR2GRAY)
        tpl_base = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
    else:
        search_m = search
        tpl_base = template

    base_scale = H / float(ref_height)
    best_score = -1.0
    best_rect = (ox, oy, 0, 0)

    sh, sw = search_m.shape[:2]
    for sf in scale_factors:
        sc = base_scale * sf
        tw = max(8, int(round(tpl_base.shape[1] * sc)))
        th = max(8, int(round(tpl_base.shape[0] * sc)))
        if tw > sw or th > sh:
            continue
        interp = cv2.INTER_AREA if sc < 1.0 else cv2.INTER_LINEAR
        tpl_r = cv2.resize(tpl_base, (tw, th), interpolation=interp)

        res = cv2.matchTemplate(search_m, tpl_r, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if max_val > best_score:
            best_score = float(max_val)
            best_rect = (ox + int(max_loc[0]), oy + int(max_loc[1]), tw, th)
            if sf == 1.0 and best_score >= 0.80:
                break

    return best_score, best_rect


# ──────────────────────────────────────────────────────────────────────
# 通用资源加载
# ──────────────────────────────────────────────────────────────────────

@dataclass
class DishInfo:
    id: str
    name: str
    recipe: str
    tab: str
    thumb_path: Path
    template_path: Path
    ocr_aliases: list[str]
    ref_height: float = REF_HEIGHT
    custom: bool = False


def load_dish_catalog(assets_dir: Path = ASSETS_DIR) -> list[DishInfo]:
    dishes_dir = assets_dir / "dishes"
    meta_path = dishes_dir / "dishes.json"
    items: list[DishInfo] = []
    for meta_path in (meta_path, dishes_dir / "custom.json"):
        if not meta_path.exists():
            continue
        raw = json.loads(meta_path.read_text(encoding="utf-8"))
        for row in raw:
            items.append(
                DishInfo(
                    id=row["id"],
                    name=row["name"],
                    recipe=row.get("recipe", ""),
                    tab=row.get("tab", "简单"),
                    thumb_path=dishes_dir / row["thumb"],
                    template_path=dishes_dir / row["template"],
                    ocr_aliases=list(row.get("ocr_aliases", [row["name"]])),
                    ref_height=float(row.get("ref_height", REF_HEIGHT)),
                    custom=bool(row.get("custom", False)),
                )
            )
    return items



def load_ui_templates(assets_dir: Path = ASSETS_DIR) -> dict[str, np.ndarray]:
    folder = assets_dir / "ui"
    ui = {name: load_image(folder / f"{name}.png")
          for name in ("cook_start_btn", "cook_max_btn", "cook_esc_skip", "reward_banner",
                       "reward_gift", "reward_dots", "reward_next", "perfect_title", "cook_level")}
    # 可直接放入一张完整游戏客户区截图。只比较中央弹窗，OCR 仍检查危险词。
    if (folder / "high_grade.png").is_file():
        ui["high_grade"] = popup_signature(load_image(folder / "high_grade.png"))
    return ui


@dataclass
class CookFrameState:
    state: str  # MENU | REWARD | PERFECT | COOK_LEVEL | CUTSCENE_SKIP | COOK_ANIM
    start_btn_rect: tuple[int, int, int, int] | None = None
    start_btn_score: float = 0.0
    start_btn_enabled: bool = False
    max_btn_rect: tuple[int, int, int, int] | None = None
    slider_fill_ratio: float = 0.0
    slider_track_rect: tuple[int, int, int, int] | None = None
    skip_rect: tuple[int, int, int, int] | None = None
    skip_score: float = 0.0
    reward_score: float = 0.0
    verified: bool = False


def _yellow_mask(bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    return (hsv[:, :, 0] >= 17) & (hsv[:, :, 0] <= 32) & (hsv[:, :, 1] >= 100) & (hsv[:, :, 2] >= 185)


def detect_cook_state(frame: np.ndarray, ui: dict[str, np.ndarray]) -> CookFrameState:
    """在小图上查固定控件，点击位置始终换算回原客户区。"""
    h, w = frame.shape[:2]
    if h <= 800:
        return _detect_controls(frame, ui)
    width = round(w * 799 / h)
    sample = cv2.resize(frame, (width, 799), interpolation=cv2.INTER_LINEAR)
    result = _detect_controls(sample, ui)
    for attr in ("start_btn_rect", "max_btn_rect", "slider_track_rect", "skip_rect"):
        rect = getattr(result, attr)
        if rect:
            x, y, rw, rh = rect
            setattr(result, attr, (round(x*w/width), round(y*h/799), round(rw*w/width), round(rh*h/799)))
    return result


def _reward_layout(frame, ui, banner):
    """物品页淡入时礼盒和点线先出现。标题完全展开后可用底部继续图案复核。"""
    def score(name, roi, scales=(1.,)):
        if name not in ui:
            return 0.
        return match_template_scaled(frame, ui[name], roi, gray=True, scale_factors=scales)[0]

    if banner and score("reward_next", (.40, .89, .60, .96), (1., .96, 1.04)) >= .73:
        return True
    gift = score("reward_gift", (.45, .13, .55, .245), (1., .92, 1.10))
    if gift < .80:
        return False
    # 礼盒随入场动画缩放，分隔点线的高度不变。拒绝孤立的黄色图标。
    center = crop_norm(frame, (.49, .185, .51, .213))[0]
    hsv = cv2.cvtColor(center, cv2.COLOR_BGR2HSV)
    if cv2.inRange(hsv, (12, 75, 70), (33, 255, 255)).mean() < 150:
        return False
    return banner or (gift >= .90 and score("reward_dots", (.34, .283, .476, .303)) >= .75)


def _perfect_layout(frame, ui):
    # 盛宴与完美烹饪的标题不同，左上两行浅色字和金色菜名的排版相同。
    # 坐标按窗口高度缩放。用笔画间隙排除雪地、灯光等大面积色块。
    height = frame.shape[0]
    def lettering(left, top, right, bottom, gold=False):
        region = frame[round(top*height):round(bottom*height), round(left*height):round(right*height)]
        if not region.size or region.shape[1] < 2:
            return False
        mask = (_yellow_mask(region) if gold else
                cv2.inRange(cv2.cvtColor(region, cv2.COLOR_BGR2HSV), (0, 0, 195), (179, 75, 255)) > 0)
        return .12 <= mask.mean() <= .72 and np.diff(mask, axis=1).mean() >= .035

    if (lettering(.05, .15, .29, .19, gold=True)
            and lettering(.05, .10, .35, .134)
            and lettering(.105, .04, .32, .082)):
        return True
    # 原有标题模板兼容其他排版。
    if "perfect_title" not in ui:
        return False
    score, (x, y, w, h) = match_template_scaled(
        frame, ui["perfect_title"], (.012, .02, .30, .103), gray=True)
    if score < .76:
        return False
    name = frame[y+round(2.6*h):y+round(3.6*h), x:x+w]
    return bool(name.size and _yellow_mask(name).mean() >= .10)


def _detect_controls(frame, ui):
    H, W = frame.shape[:2]

    # 1) 检查 MENU：右下角「开始烹饪」按钮模板匹配（灰度+彩色，确保按钮变灰时也能识别到我们在菜单内！）
    start_score_gray = 0.0
    start_rect = (0, 0, 0, 0)
    if "cook_start_btn" in ui:
        start_score_gray, start_rect = match_template_scaled(
            frame,
            ui["cook_start_btn"],
            roi_norm=(0.68, 0.82, 1.0, 1.0),
            gray=True,
        )

    menu = None
    if start_score_gray >= 0.62:
        sx, sy, sw, sh = start_rect
        btn_crop = frame[max(0, sy) : min(H, sy + sh), max(0, sx) : min(W, sx + sw)]
        yellow_ratio = float(_yellow_mask(btn_crop).mean()) if btn_crop.size else 0.0
        # 正常可制作时按钮底色为鲜亮金黄（yellow_ratio ~0.72）；材料不足灰显时明显偏低（<0.30）
        start_enabled = yellow_ratio >= 0.35

        # 定位 MAX 按钮与滑条区域（相对开始烹饪按钮左侧推算，并结合 MAX 模板精定位）
        max_rect = None
        if "cook_max_btn" in ui:
            ms, mr = match_template_scaled(frame, ui["cook_max_btn"], roi_norm=(0.55, 0.78, 0.91, 0.98), gray=True)
            if ms >= 0.60:
                max_rect = mr

        # 测量滑条黄色填充占比：滑条位于开始烹饪左侧
        scale = H / REF_HEIGHT
        track_x1 = max(0, int(sx - 535 * scale))
        track_x2 = max(track_x1 + 10, int(sx - 180 * scale))
        track_y1 = max(0, int(sy + 14 * scale))
        track_y2 = min(H, int(sy + 68 * scale))
        track_crop = frame[track_y1:track_y2, track_x1:track_x2]
        # 逐列检查是否包含黄色像素 -> 更准确反映滑块推到了最右端
        if track_crop.size:
            ym = _yellow_mask(track_crop)
            col_has_yellow = ym.mean(axis=0) > 0.25
            fill_ratio = float(col_has_yellow.mean())
        else:
            fill_ratio = 0.0

        menu = CookFrameState(
            state="MENU",
            start_btn_rect=start_rect,
            start_btn_score=start_score_gray,
            start_btn_enabled=start_enabled,
            max_btn_rect=max_rect,
            slider_fill_ratio=fill_ratio,
            slider_track_rect=(track_x1, track_y1, track_x2 - track_x1, track_y2 - track_y1),
        )

        if start_enabled:
            return menu

    # 2) 检查 REWARD（「获得物品」结算画面）
    rew_score = 0.0
    if "reward_banner" in ui:
        rew_score, _ = match_template_scaled(
            frame,
            ui["reward_banner"],
            roi_norm=(0.35, 0.16, 0.65, 0.38),
            gray=True,
        )
    # 辅助校验：中上「获得物品」文字区域的亮黄色比例。只靠黄字和暖底无法区分特殊结算。
    rew_crop, _, _ = crop_norm(frame, (0.43, 0.23, 0.57, 0.31))
    rew_yellow = float(_yellow_mask(rew_crop).mean()) if rew_crop.size else 0.0
    banner = rew_score >= 0.72 and rew_yellow >= 0.035
    verified = _reward_layout(frame, ui, banner) if menu is None else False
    if banner or verified:
        return CookFrameState(state="REWARD", reward_score=rew_score, verified=verified)

    # 3) 检查 CUTSCENE_SKIP（右上角「Esc 跳过」）
    # 实录确认：未悬停时「跳过」为纯白色（white~0.20），鼠标悬停时变为亮黄色（yellow~0.14），
    # 而左侧实心深棕色 Esc 药丸在过场中匹配度高达 0.96~0.99（非过场 <=0.54），完全不受昼夜背景影响。
    skip_score = 0.0
    skip_rect = None
    if "cook_esc_skip" in ui:
        tpl = ui["cook_esc_skip"]
        esc_pill = tpl[8:52, 2:80]
        es, er = match_template_scaled(
            frame,
            esc_pill,
            roi_norm=(0.82, 0.01, 0.96, 0.11),
            gray=True,
        )
        if es >= 0.72:
            ex, ey, ew, eh = er
            tx1 = min(W - 1, ex + ew)
            tx2 = min(W, int(ex + ew * 3.0))
            ty1 = max(0, ey - 6)
            ty2 = min(H, ey + eh + 6)
            txt_crop = frame[ty1:ty2, tx1:tx2]
            if txt_crop.size:
                hsv_t = cv2.cvtColor(txt_crop, cv2.COLOR_BGR2HSV)
                txt_white = float(((hsv_t[:, :, 2] >= 200) & (hsv_t[:, :, 1] <= 75)).mean())
                txt_yellow = float(_yellow_mask(txt_crop).mean())
                if max(txt_white, txt_yellow) >= 0.06:
                    skip_score = es
                    skip_rect = er
    if skip_rect is not None:
        return CookFrameState(state="CUTSCENE_SKIP", skip_rect=skip_rect, skip_score=skip_score)

    if menu is None and _perfect_layout(frame, ui):
        return CookFrameState(state="PERFECT", verified=True)
    if menu is None and "cook_level" in ui:
        # 只取厨师徽章上半部，避开等级数字。徽章本身不代表高级菜。
        score, (x, y, w, h) = match_template_scaled(
            frame, ui["cook_level"], (.01, .83, .16, .96), gray=True)
        badge = frame[y:y+h, x:x+w]
        if score >= .86 and badge.size and _yellow_mask(badge).mean() > .18:
            return CookFrameState(state="COOK_LEVEL")
    return menu or CookFrameState(state="COOK_ANIM")


def is_card_selected(frame: np.ndarray, icon_rect: tuple[int, int, int, int]) -> bool:
    """检测菜品网格中匹配到的图标外围是否带有选中态的暖棕金色边框。"""
    H, W = frame.shape[:2]
    x, y, w, h = icon_rect
    # 图标核心为 132x132，位于 242x286 卡片的偏移 (55, 54) 处 -> 换算卡片外框边界
    scale = w / 132.0
    cx1 = max(0, int(round(x - 55 * scale)))
    cy1 = max(0, int(round(y - 54 * scale)))
    cx2 = min(W - 1, int(round(cx1 + 242 * scale)))
    cy2 = min(H - 1, int(round(cy1 + 286 * scale)))
    if cx2 - cx1 < 40 or cy2 - cy1 < 40:
        return False

    # 采样卡片外圈四条边框像素：选中态在白卡外围有一圈明显的暖棕金色框（outer_gold ~0.75，未选中 <=0.15）
    pad_in = max(1, int(round(2 * scale)))
    pad_out = max(4, int(round(14 * scale)))
    strips = [
        frame[max(0, cy1 - pad_out) : max(0, cy1 - pad_in), cx1:cx2],
        frame[min(H, cy2 + pad_in) : min(H, cy2 + pad_out), cx1:cx2],
        frame[cy1:cy2, max(0, cx1 - pad_out) : max(0, cx1 - pad_in)],
        frame[cy1:cy2, min(W, cx2 + pad_in) : min(W, cx2 + pad_out)],
    ]
    gold_hits = 0
    total = 0
    for st in strips:
        if st.size == 0:
            continue
        hsv = cv2.cvtColor(st, cv2.COLOR_BGR2HSV)
        gm = (hsv[:, :, 0] >= 10) & (hsv[:, :, 0] <= 26) & (hsv[:, :, 1] >= 90) & (hsv[:, :, 2] >= 80) & (hsv[:, :, 2] <= 220)
        gold_hits += int(gm.sum())
        total += int(gm.size)
    return (gold_hits / max(1, total)) >= 0.42


def find_dish_in_grid(
    frame: np.ndarray,
    dish_template: np.ndarray,
    ref_height: float = REF_HEIGHT,
) -> tuple[float, tuple[int, int, int, int], bool]:
    """在左侧菜谱网格内搜索指定菜品图标，返回 (score, icon_rect, is_selected)。"""
    score, rect = match_template_scaled(
        frame,
        dish_template,
        roi_norm=(0.01, 0.10, min(.49, .59*frame.shape[0]/frame.shape[1]), 0.91),
        ref_height=ref_height,
        scale_factors=(1.0, 0.96, 1.04),
        gray=False,
    )
    selected = is_card_selected(frame, rect) if score >= 0.65 else False
    return score, rect, selected


def selected_images(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """仅在菜单中且恰有一张卡片带金框时，返回缩略图和识别区域。"""
    scale = frame.shape[0] / REF_HEIGHT
    side = round(132 * scale)
    hits = []
    for y in (184, 491, 798, 1105):
        for x in (73, 336, 599):
            ix, iy = round((x+55)*scale), round((y+54)*scale)
            if is_card_selected(frame, (ix, iy, side, side)):
                hits.append((ix, iy))
    if len(hits) != 1:
        raise ValueError("请让菜谱回到顶部，点选前四行的一张菜品卡片，让金色外框完整可见。")
    x, y = hits[0]
    pad = round(19 * scale)
    return frame[y-pad:y+side+pad, x-pad:x+side+pad], frame[y:y+side, x:x+side]


def add_dish(assets_dir: Path, name: str, thumb: np.ndarray, template: np.ndarray, height: float) -> DishInfo:
    """单独保存自定义索引，保留内置菜谱，写入成功后原子替换索引。"""
    if not name.strip() or height <= 0 or min(template.shape[:2]) < 16 or template.std() < 4:
        raise ValueError("请使用清晰的菜品图标截图，并填写菜名。")
    uid = f"custom_{uuid4().hex}"
    folder = assets_dir / "dishes"
    path = folder / "custom.json"
    custom = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    data = dict(id=uid, name=name.strip(), tab="自定义", thumb=f"{uid}_thumb.png",
                template=f"{uid}_tpl.png", ref_height=height, custom=True)
    for key, img in (("thumb", thumb), ("template", template)):
        ok, encoded = cv2.imencode(".png", img)
        if not ok:
            raise ValueError("无法保存菜品截图。")
        (folder / data[key]).write_bytes(encoded.tobytes())
    custom.append(data)
    temp = folder / f"{uid}.tmp"
    temp.write_text(json.dumps(custom, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)
    return load_dish_catalog(assets_dir)[-1]


def popup_signature(image: np.ndarray) -> np.ndarray:
    area = crop_norm(image, (.28, .15, .72, .74))[0]
    return cv2.cvtColor(cv2.resize(area, (96, 72), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)


def extra_signals(image: np.ndarray, template: np.ndarray | None) -> tuple[bool, bool]:
    """先筛暗背景和中部亮卡片/底部浅字。模板只提供第二条视觉依据。"""
    sample = cv2.resize(image, (240, 144), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY)
    margins = np.hstack([gray[12:122, :45], gray[12:122, -45:]])
    dark = np.mean(margins < 115) >= .58
    card = gray[21:98, 62:178]
    bright = np.mean(card > 166) > .021 and card.std() > 24
    hsv = cv2.cvtColor(sample[103:140, 58:182], cv2.COLOR_BGR2HSV)
    light = cv2.inRange(hsv, (0, 0, 174), (179, 98, 255))
    prompt = np.count_nonzero(np.any(light, axis=0)) >= 16 and .005 < np.mean(light > 0) < .25
    matched = False
    if template is not None and template.std() > 20:
        sig = popup_signature(image)
        matched = float(cv2.matchTemplate(sig, template, cv2.TM_CCOEFF_NORMED)[0, 0]) >= .93
    # 角色特写也有暗角和高光，普通动画不应因此启动全屏 OCR。
    return bool(dark and (bright or prompt) and card.mean() > margins.mean() + 38), matched


_FORBIDDEN = ("开始烹饪", "购买", "支付", "充值", "取消", "退出", "好友", "设置", "商店",
              "删除", "交易", "消耗", "结成挚友", "确认", "跳过")
_GRADE = ("大成功", "高级", "完美", "特别料理", "特殊料理", "招牌", "额外", "双倍")
_NEXT = ("点击继续", "点击屏幕继续", "点击任意", "点击空白", "轻触继续", "单击继续", "点按继续")


def reward_kind(texts: list[str], *, matched: bool = False, banner: bool = False) -> str | None:
    text = "".join("".join(texts).split())
    if any(word in text for word in _FORBIDDEN):
        return None
    if any(word in text for word in _GRADE) or (text and matched):
        return "HIGH_GRADE_REWARD"
    if banner or "获得物品" in text or "获得道具" in text:
        return "REWARD"
    if any(word in text for word in _NEXT):
        return "EXTRA_CONTINUE"
    return None
