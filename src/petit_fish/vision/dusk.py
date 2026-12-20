"""不同时段的海面与鱼影颜色特征。寻鱼和长按抛竿共用同一组判据。"""
import cv2
import numpy as np

from petit_fish.core.types import PixelRect


def daylight_body(h: np.ndarray, s: np.ndarray, sea_h: int, sea_s: int) -> np.ndarray:
    """以当前水色为基准找偏蓝的暗影，只与水面内的亮度落差配合使用。"""
    return ((h >= max(67, sea_h - 3)) & (h <= min(118, sea_h + 16))
            & (s >= max(80, sea_s - 50)))


def brown_water(hsv: np.ndarray) -> np.ndarray:
    return cv2.inRange(hsv, (4, 38, 47), (20, 132, 150)) > 0


def orange_water(hsv: np.ndarray) -> np.ndarray:
    return cv2.inRange(hsv, (2, 90, 88), (9, 151, 153)) > 0


def cool_water(hsv: np.ndarray) -> np.ndarray:
    # 日落转夜间的灰绿水色，饱和度不足以通过蓝色远海判据。
    return cv2.inRange(hsv, (78, 24, 38), (101, 149, 162)) > 0


def blue_body(hsv: np.ndarray) -> np.ndarray:
    return cv2.inRange(hsv, (97, 72, 19), (126, 203, 113)) > 0


def dusk_body(hsv: np.ndarray) -> np.ndarray:
    # 晚霞下鱼身仍是冷色，但饱和度很低，局部会偏紫。只在已确认的水域内使用。
    return cv2.inRange(hsv, (88, 17, 19), (148, 139, 102)) > 0


def side_shadow(image: np.ndarray, water: np.ndarray, offset: PixelRect) -> PixelRect | None:
    """仅在已确认水域的下缘寻找侧方近鱼，避开角色、脚下倒影和右下角工具栏。"""
    fh, fw = image.shape[:2]
    y0, y1 = round(.47*fh), round(.76*fh)
    for x0, x1 in ((0, round(.43*fw)), (round(.57*fw), fw)):
        tile = image[y0:y1, x0:x1]
        hsv = cv2.cvtColor(tile, cv2.COLOR_BGR2HSV)
        v = hsv[:, :, 2]
        # 颜色测量用更大的邻域，避免近鱼本身压低背景值。
        bg = cv2.blur(v, (77, 71))
        mask = (blue_body(hsv) | dusk_body(hsv)) & (cv2.subtract(bg, v) >= 8)
        mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3,3), np.uint8))
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        for k, (x,y,w,h,area) in enumerate(stats[1:], 1):
            if not (95 <= area <= 3400 and 10 <= min(w,h) and 20 <= max(w,h) <= 97
                    and .23*w*h <= area <= .81*w*h and max(w,h) <= 4.3*min(w,h)):
                continue
            if (x < 9 or y < 9 or x+w+9 >= tile.shape[1] or y+h+9 >= tile.shape[0]
                    or not .52*fh <= y0+y+h/2 <= .71*fh):
                continue
            # 目标上方必须连接到之前确认过的水面。桥柱和近岸石缝不能单靠色差触发。
            a = max(0, x0+x-offset.x-10)
            b = min(water.shape[1], x0+x+w-offset.x+10)
            t = max(0, y0+y-offset.y-25)
            z = min(water.shape[0], y0+y+h-offset.y)
            if b-a < w*.42 or z <= t or np.mean(water[t:z,a:b]) < 150:
                continue
            patch = hsv[y-9:y+h+9, x-9:x+w+9]
            rim = np.ones(patch.shape[:2], bool)
            rim[9:9+h,9:9+w] = False
            if np.mean((cool_water(patch) | brown_water(patch))[rim]) < .61:
                continue
            body = hsv[y:y+h,x:x+w][labels[y:y+h,x:x+w] == k]
            ch, _, cv = np.median(body, axis=0)
            bh, _, bv = np.median(patch[rim], axis=0)
            # 亮暗斑驳的草地阴影也会有蓝色核心，近鱼外围应是相对平滑的水面。
            if ch-bh < 7 or bv-cv < 11 or np.std(body[:, 2]) > 11 or np.std(patch[rim, 2]) > 12:
                continue
            return PixelRect(int(x+x0), int(y+y0), int(w), int(h))
    return None


def calm_shallows(hsv: np.ndarray, std: np.ndarray, visible: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """没有明显波峰时，验证连到画面边缘、由远及近逐渐变暗的平滑水带。"""
    h, w = std.shape
    empty = np.zeros((h, w), np.uint8)
    # 落日前橙红水面亮度更高。额外颜色只有在上方连片且有明显水深渐变时才有效。
    orange = orange_water(hsv)
    tone = (brown_water(hsv) | cool_water(hsv) | orange) & visible
    if np.count_nonzero(tone) < .055*h*w:
        return empty, empty
    smooth = tone & (std < 2.6)
    clean = cv2.morphologyEx(smooth.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(clean)
    accepted = np.zeros(n, np.uint8)
    v = hsv[:, :, 2]
    for i, (x, y, cw, ch, area) in enumerate(stats[1:], 1):
        if area < .05*h*w or cw < .14*w or ch < .19*h or y > .49*h:
            continue
        if x > .04*w and x+cw < .96*w and y > .08*h:
            continue
        yy, xx = np.nonzero(labels[y:y+ch, x:x+cw] == i)
        values = v[y+yy, x+xx]
        # 任务栏可能只留下一条细窄的上沿，按有效水像素取上下四分位。
        q1, q3 = np.percentile(yy, (25, 75))
        if q3-q1 < .12*h:
            continue
        upper = values[yy <= q1]
        lower = values[yy >= q3]
        # 大块平涂沙地和木板不能仅凭颜色通过。要求有实测的水深渐变。
        drop = float(np.median(upper)) - float(np.median(lower))
        normal = drop >= 7 and np.median(values) < 108
        sunlit = (y < .08*h and cw > .47*w and area > .13*h*w and drop >= 16
                  and np.mean(orange[y+yy, x+xx]) > .70)
        if (normal or sunlit) and np.median(std[y+yy, x+xx]) < 1.25:
            accepted[i] = 255
    pure = accepted[labels]
    if not np.any(pure):
        return empty, empty
    # 浅水可透出绿色海床。只补回紧贴已确认水域的低饱和过渡带与冷色鱼身。
    near = cv2.dilate(pure, np.ones((65, 81), np.uint8)) > 0
    bed = cv2.inRange(hsv, (0, 8, 37), (83, 112, 129)) > 0
    extension = near & visible & (tone | (bed & (std < 5.5)) | dusk_body(hsv) | blue_body(hsv))
    water = cv2.morphologyEx(pure | (extension.astype(np.uint8)*255), cv2.MORPH_CLOSE,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 15)))
    water[~visible] = 0
    return water, pure
