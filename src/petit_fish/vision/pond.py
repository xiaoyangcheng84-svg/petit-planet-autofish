"""中央渔场可抛区域。使用持竿画面区分池面、水帘、岸地和分隔堤。"""
from __future__ import annotations

import cv2
import numpy as np

from petit_fish.vision.day_sea import dark_body
from petit_fish.vision.dusk import olive_surface


def sunlit_water(hsv: np.ndarray) -> np.ndarray:
    """日照下池底偏绿，画面中的草地则偏黄。只保留有局部连续性的水色。"""
    green = cv2.inRange(hsv, (56, 78, 62), (80, 195, 183))
    return cv2.morphologyEx(green, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def pond_green(hsv: np.ndarray) -> np.ndarray:
    """识别池水和局部测光共用的绿色范围，低饱和浅水须成片出现。"""
    pale = cv2.inRange(hsv, (56, 47, 82), (80, 100, 185))
    return sunlit_water(hsv) | cv2.morphologyEx(pale, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))


def extra_water(hsv: np.ndarray) -> np.ndarray:
    """晨昏灰青水面和日间高亮水面，排除高亮低饱和雪岸和深蓝水帘。"""
    cool = cv2.inRange(hsv, (81, 86, 55), (99, 117, 160))
    bright = cv2.inRange(hsv, (81, 125, 173), (100, 255, 218))
    return cv2.morphologyEx(cool | bright, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))


def pond_surface(hsv: np.ndarray, green: np.ndarray, *, max_hue=113, olive=None) -> np.ndarray:
    surface = cv2.inRange(hsv, (72, 106, 21), (max_hue, 255, 183)) | green | extra_water(hsv)
    surface |= olive_surface(hsv) if olive is None else olive
    # 鱼身覆盖浅水中心时，周边仍需有实测池水，不能单靠低饱和蓝灰色判断落点。
    if cv2.countNonZero(green) > .10*green.size:
        near = cv2.dilate(green, np.ones((31, 31), np.uint8))
        surface |= cv2.inRange(hsv, (84, 86, 30), (105, 160, 137)) & near
    return surface


def sunlit_body(hsv: np.ndarray, water_v: float, water_s: float = 120.) -> np.ndarray:
    """沿用海鱼的相对亮度判据。绿池的鱼身比投到池底的影子更蓝。"""
    if water_s < 100:
        return cv2.inRange(hsv, (84, max(86, round(water_s+12)), 28),
                           (105, 255, min(136, round(.84*water_v))))
    return dark_body(hsv, round(water_v)) & cv2.inRange(hsv, (88, 148, 28), (101, 255, 255))


def pond_body(hsv: np.ndarray, water_hsv) -> np.ndarray:
    """依周围水色选鱼身。青池内可与水面等亮，深夜水色饱和时鱼身反而褪色。"""
    bh, bs, bv = water_hsv
    if bh <= 80:
        return sunlit_body(hsv, bv, bs) > 0
    h, s, v = cv2.split(hsv)
    blue = (h >= max(88, min(102, bh+5))) & (h <= 113) & (v >= 21) & (v < 161)
    vivid = ((s >= max(158, min(220, bs+8))) | ((v <= bv-11) & (s >= 154)))
    vivid &= (h >= bh+7) | (v < bv-10) | (s >= bs+17)
    if 95 <= bh <= 108 and bs >= 228 and bv <= 162:
        vivid |= (h >= 99) & (s >= 154) & (s < 243) & (v <= bv-5)
    return blue & vivid


class PondView:
    """坐标统一到宽 480 的工作图。白沫与紧邻的长蓝色水帘共同构成瀑布。"""

    def __init__(self, image):
        self.scale = 480/image.shape[1]
        self.height = round(image.shape[0]*self.scale)
        small = cv2.resize(image, (480,self.height), interpolation=cv2.INTER_LINEAR)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        foam = cv2.inRange(hsv,(88,66,202),(113,215,255))
        curtain = cv2.inRange(hsv,(102,173,45),(114,255,255))
        # 抹去小鱼、人物服饰的蓝色碎片和白圈细线，横向、纵向水帘用同一判据。
        curtain = cv2.morphologyEx(curtain,cv2.MORPH_OPEN,np.ones((4,4),np.uint8))
        foam = cv2.morphologyEx(foam,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
        seam = cv2.dilate(curtain,np.ones((9,9),np.uint8)) & foam
        seam = cv2.morphologyEx(seam,cv2.MORPH_CLOSE,np.ones((7,7),np.uint8))
        _,labels,stats,_ = cv2.connectedComponentsWithStats(seam)
        long_edge = (stats[:,4] >= 60) & (stats[:,2:4].max(axis=1) >= 30)
        long_edge[0] = False
        falls = long_edge[labels].astype(np.uint8)
        self.falls = cv2.dilate(falls,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(25,23))) > 0
        # 连片深蓝的水帘上端距白沫更远。要求与白沫相连，单独的蓝鱼不计入。
        _,blue,_,_ = cv2.connectedComponentsWithStats(curtain)
        joined = np.unique(blue[cv2.dilate(falls,np.ones((11,11),np.uint8)) > 0])
        connected = np.isin(blue,joined[joined != 0])
        self.falls |= connected & (cv2.dilate(falls,np.ones((85,85),np.uint8)) > 0)
        green = pond_green(hsv)
        olive = olive_surface(hsv)
        surface = pond_surface(hsv, green, max_hue=111, olive=olive)
        surface[self.falls] = 0
        surface = cv2.morphologyEx(surface,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
        self.surface = cv2.morphologyEx(surface,cv2.MORPH_OPEN,np.ones((5,5),np.uint8)) > 0
        self.night = cv2.inRange(hsv, (79, 130, 24), (106, 255, 148)) > 0
        deep = cv2.inRange(hsv, (102, 150, 25), (106, 255, 85))
        self.cyan = (cv2.inRange(hsv,(72,108,23),(101,255,178)) | green | deep
                     | extra_water(hsv) | olive) > 0

    def line_reachable(self, point):
        """走线站位的射程与近岸检查。只适用于持竿视角，蓄力后的镜头会放大。"""
        x, y = np.asarray(point)*self.scale
        dx, dy = (x-240)/self.height, y/self.height-.65
        # 纵深有透视压缩。将侧方偏移一并计入，避免转正后远鱼落到射程外。
        distance = float(np.hypot(.8*dx, dy))
        if distance > .40:
            return False
        if distance <= .135:
            return True
        # 从脚下朝鱼影看最近一段水。人物遮住中间时，允许任意一侧有连续水面。
        # 侧带垂直于抛竿方向，避免把更远处的同一片水当成近岸水。
        along = np.linspace(.115, min(.175, distance), 7)[:, None]/distance
        across = np.array([-.105, 0., .105])[None, :]/np.hypot(dx, dy)
        xs = np.rint(240+self.height*(dx*along-dy*across)).astype(int)
        ys = np.rint(self.height*(.65+dy*along+dx*across)).astype(int)
        xs = np.clip(xs[..., None]+np.arange(-3, 4), 0, 479)
        ys = np.clip(ys[..., None], 0, self.height-1)
        wet = (self.surface[ys, xs] & ~self.falls[ys, xs]).mean(axis=2) >= .57
        return bool((wet[:-3] & wet[1:-2] & wet[2:-1] & wet[3:]).any())

    def clear(self, point, *, aiming=False, walking=False, night=False):
        """投点周围必须有真实水色，投点到近岸之间不能再跨越一道陆地。"""
        x, y = (round(v*self.scale) for v in point)
        if not (20 <= x < 460 and 15 <= y < self.height*(.81 if walking else .70)):
            return False
        if self.falls[y-3:y+4,x-3:x+4].any():
            return False
        area = np.s_[y-14:y+15,x-19:x+20]
        if self.surface[area].mean() < (.48 if aiming else .63) or self.cyan[area].mean() < .11:
            return False
        if aiming or walking:
            return True
        # 人物、鱼竿会遮住最后一小段，只检查落点到角色之前的水道。
        k = np.linspace(0,.85,32)
        xs = np.rint(x+(240-x)*k).astype(int)
        ys = np.rint(y+(self.height*.63-y)*k).astype(int)
        strip = (ys[:,None], xs[:,None]+np.arange(-3,4))
        pixels = self.surface[strip]
        if night:
            # 夜间岸上的暗草与铺装也会进入普通池水掩码。只把重新出现的深青水算作隔堤另一侧。
            pixels &= self.night[strip]
        path = pixels.mean(axis=1) > .52
        dry = np.where(~path[:-2] & ~path[1:-1] & ~path[2:])[0]
        return not len(dry) or path[dry[0]+3:].sum() < 4
