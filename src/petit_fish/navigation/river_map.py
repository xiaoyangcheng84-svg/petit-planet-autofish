"""自建渔场的大地图定位。仅在地图界面读角色箭头，坐标始终以导入原图为准。"""
from __future__ import annotations

import math

import cv2
import numpy as np

from petit_fish.core.types import Pose2D
from .localizer import wrap_angle_deg
from .schema import RiverCalibration


def _arrow_mask(image, hsv):
    hue, sat, val = hsv
    h, s, v = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
    dh = np.abs(h.astype(np.int16) - hue)
    return ((np.minimum(dh, 180-dh) <= 10) & (s >= max(60, sat-85))
            & (v >= max(60, val-85))).astype(np.uint8)


def _center(contour):
    m = cv2.moments(contour)
    return np.array([m["m10"], m["m01"]]) / max(m["m00"], 1e-6)


def sample_arrow(image, center, tip, origin, scale) -> RiverCalibration:
    """用实际地图上的色块及箭尖方向标定，避免写死颜色、朝向或图标大小。"""
    h, w = image.shape[:2]
    x, y = center
    if not (1 <= x < w-1 and 1 <= y < h-1):
        raise ValueError("请在角色箭头的有色区域内点选。")
    rgb = np.median(image[y-1:y+2, x-1:x+2], axis=(0, 1)).astype(np.uint8)
    hsv = tuple(map(int, cv2.cvtColor(rgb.reshape(1, 1, 3), cv2.COLOR_BGR2HSV)[0, 0]))
    if hsv[1] < 65 or hsv[2] < 65:
        raise ValueError("请点箭头内部的彩色区域，避开白边和文字。")
    contours, _ = cv2.findContours(_arrow_mask(image, hsv), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        if cv2.pointPolygonTest(c, (float(x), float(y)), False) < 0:
            continue
        radius = max(cv2.boundingRect(c)[2:])
        if not (6 <= radius <= h*.10 and cv2.contourArea(c) >= 14):
            break
        dx, dy = np.asarray(tip) - _center(c)
        if not .28*radius <= math.hypot(dx, dy) <= 1.2*radius:
            raise ValueError("第二个点请点在同一箭头的尖端。")
        contour = cv2.approxPolyDP(c, .65, True).reshape(-1, 2)
        return RiverCalibration(frame_width=w, frame_height=h, origin=origin, scale=scale,
                                hsv=hsv, arrow=contour.tolist(), yaw=math.degrees(math.atan2(dy, dx)))
    raise ValueError("无法分离玩家箭头，请换一处背景或点选箭头内部。")


def _shape(contour, angle=0.):
    # 以质心为锚点，保留箭头的长宽比。统一面积后比较不同朝向的轮廓。
    pts = (contour.reshape(-1, 2) - _center(contour)) * (19 / math.sqrt(cv2.contourArea(contour)))
    matrix = cv2.getRotationMatrix2D((0, 0), -angle, 1.)[:, :2]
    poly = np.rint(pts @ matrix.T + 32).astype(np.int32)
    return cv2.fillPoly(np.zeros((65, 65), np.uint8), [poly], 1)


def player_marker(image, *, faded=False):
    """识别角色身旁的橙色三角。排除同色的头像、地图标题和底部工具栏。"""
    h, w = image.shape[:2]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    # 地图暗角会把橙色标记压暗到 V≈200，不能因此每次都拖动地图。
    mask = cv2.inRange(hsv, (9, 113, 126) if faded else (11, 155, 168), (24, 255, 255))
    if faded:
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3,3),np.uint8))
    mask[:int(.08*h)] = mask[int(.81*h):] = 0
    mask[:, :int(.07*w)] = mask[:, int(.94*w):] = 0
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hits = []
    for c in contours:
        area = cv2.contourArea(c)
        if not .00012*h*h < area < .00072*h*h:
            continue
        hull = cv2.convexHull(c)
        if area < .80*cv2.contourArea(hull):
            continue
        _, triangle = cv2.minEnclosingTriangle(hull)
        tri = triangle.reshape(3, 2)
        sizes = [np.linalg.norm(tri[i-1]-tri[i-2]) for i in range(3)]
        i = int(np.argmax(sizes))
        base = tri[i-1]-tri[i-2]
        width = np.linalg.norm(base)
        if not .018*h < width < .070*h or max(sizes)/sorted(sizes)[1] < (1.09 if faded else 1.18):
            continue
        # 尖端在最长边的对面。最长边法线比圆角尖端的单个像素稳定。
        normal = np.array([-base[1], base[0]])/width
        if normal @ (tri[i]-tri[i-1]) < 0:
            normal *= -1
        depth = float(normal @ (tri[i]-tri[i-1]))
        if not .28 < depth/width < .78 or area < .64*width*depth/2:
            continue
        yaw = math.degrees(math.atan2(normal[1], normal[0]))
        # 箭头会绕着角色旋转，用箭身的横向宽度估计旋转半径，消除转身造成的假位移。
        span = float(np.ptp(c.reshape(-1,2) @ (base/width)))
        center = _center(c) - normal*span*.70
        hits.append((center, yaw))
    if len(hits) > 1:
        raise ValueError("地图中有多个相似的方向标记，无法确定角色。")
    if not hits and not faded:
        return player_marker(image, faded=True)
    return hits[0] if hits else None


def offscreen_player(image):
    """家园居中时，边缘的米白色指示符指向画面外的角色。仅采信唯一候选。"""
    h, w = image.shape[:2]
    mask = cv2.inRange(image, (145,163,173), (255,255,255))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hits = []
    for contour in contours:
        x, y, width, height = cv2.boundingRect(contour)
        if not (.007*h < max(width,height) < .013*h and .005*h < min(width,height) < .010*h):
            continue
        if not .49 < cv2.contourArea(contour)/(width*height) < .85:
            continue
        cx, cy = x+width/2, y+height/2
        top = .07*h < cy < .108*h and .12*w < cx < .92*w and width > height
        side = (.065*w < cx < .10*w or .9*w < cx < .94*w) and .14*h < cy < .69*h and height > width
        if not (top or side):
            continue
        pixel = image[int(cy),int(cx)].astype(int)
        if pixel.min() < 173 or np.ptp(pixel) > 46:
            continue
        hits.append((cx, cy))
    if len(hits) == 1:
        return hits[0]
    # 头像刚进入地图暗角时白箭头消失，橙色变成暗红色。只用于拖图，不据此定位。
    strip = image[:round(.30*h)]
    dark = cv2.inRange(cv2.cvtColor(strip, cv2.COLOR_BGR2HSV), (0,112,42), (24,255,175))
    dark = cv2.morphologyEx(dark,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
    hints = []
    for x,y,bw,bh,area in cv2.connectedComponentsWithStats(dark)[2][1:]:
        if not (.08*h < y < .29*h and (.08*w < x < .23*w or .77*w < x < .93*w)
                and .016*h < max(bw,bh) < .042*h
                and .008*h < min(bw,bh) < .024*h and area >= h*h*.00012):
            continue
        pad = round(h*.024)
        name = mask[y-round(.074*h):y-round(.017*h), x-pad:x+bw+pad]
        if .08 < np.mean(name>0) < .45 and np.max(np.mean(name>0,axis=1)) > .25:
            hints.append((x+bw/2,y+bh/2))
    return hints[0] if len(hints)==1 else None


def _terrain(image):
    # 把水体、岸面和建筑分开，减弱光照和屏幕边缘暗角的影响。
    b, g, r = cv2.split(image.astype(np.float32))
    return np.clip((g-r)*2 + (b-r)*.45, -65, 180)


class StartMap:
    """一次确认起点。用整片岸线推算比例，排除同名角色文字造成的伪匹配。"""

    def __init__(self, base, points):
        pts = np.float32([(p.x, p.y) for p in points])
        self.start = pts[0]
        x, y, w, h = cv2.boundingRect(pts)
        pad = max(38,min(125,round(min(w,h)*.18)))
        self.corner = np.array([max(0,x-pad), max(0,y-pad)])
        self.crop = base[self.corner[1]:y+h+pad, self.corner[0]:x+w+pad]
        self.bias = None
        self.scale = None
        self.expected = self.start
        self.last_view = None

    def register(self, image):
        h, w = image.shape[:2]
        factor = 480/w
        view = _terrain(cv2.resize(image, (480,round(h*factor)), interpolation=cv2.INTER_AREA))
        if self.last_view is not None and view.shape == self.last_view.shape and w == self.frame_width:
            # 游戏通常在相同位置开图。角色移动只改变小范围像素。
            if np.mean(np.abs(view-self.last_view)>20) < .012:
                return self.origin+self.expected*self.scale
        ch, cw = self.crop.shape[:2]
        best = -1.
        top = int(min(view.shape[0]*.96, 475*ch/cw))
        if top < 20:
            raise ValueError("截图中的路线过窄，请保留更多周边地形。")
        heights = np.unique(np.geomspace(min(26,top), top, 52).round().astype(int))
        if self.scale is not None:
            prev = round(ch*self.scale*factor)
            heights = [prev, *(hh for hh in heights if hh != prev)]
        for height in heights:
            if height > top:
                continue
            width = max(3, round(height*cw/ch))
            patch = _terrain(cv2.resize(self.crop, (width, height), interpolation=cv2.INTER_AREA))
            if patch.std() < 9:
                continue
            result = cv2.matchTemplate(view, patch, cv2.TM_CCOEFF_NORMED)
            _, score, _, loc = cv2.minMaxLoc(result)
            if score > best:
                best, size, corner = score, height, np.array(loc)
            if self.scale is not None and score >= .82:
                break
        if best < .70:
            raise ValueError("地图上没看清完整岸线，请让渔场完整入镜，保留周边地形。")
        self.scale = size/factor/ch
        self.origin = corner/factor - self.scale*self.corner
        self.last_view = view
        self.frame_width = w
        return self.origin+self.expected*self.scale

    def locate(self, image):
        marker = player_marker(image)
        if marker is None:
            return None
        center, yaw = marker
        pt = (center-self.origin)/self.scale
        if self.bias is None:
            self.bias = self.start-pt
        self.expected = pt
        x, y = pt+self.bias
        return Pose2D(float(x), float(y), yaw, source="river_start")



class RiverMap:
    """固定大地图缩放档，匹配多处地标抵消每次开图时的平移。"""

    def __init__(self, base: np.ndarray, cal: RiverCalibration):
        self.cal = cal
        self.height, self.width = base.shape[:2]
        self.contour = np.array(cal.arrow, np.int32)
        self.area = cv2.contourArea(self.contour)
        if self.area < 14:
            raise ValueError("玩家箭头标定无效。")
        self.rotations = [_shape(self.contour, a) for a in range(0, 360, 5)]
        self.factor = min(1., 960/cal.frame_width)
        w, h = round(cal.frame_width*self.factor), round(cal.frame_height*self.factor)
        self.size = (w, h)
        x, y = cal.origin
        transform = np.float32([[cal.scale, 0, x], [0, cal.scale, y]]) * self.factor
        reference = cv2.warpAffine(cv2.cvtColor(base, cv2.COLOR_BGR2GRAY), transform, self.size)
        # 只取底图和游戏地图的重叠区。避开顶部按钮、左侧缩放条和底栏。
        left, top = max(round(.10*w), math.ceil(x*self.factor)+1), max(round(.12*h), math.ceil(y*self.factor)+1)
        right = min(round(.94*w), int((x+self.width*cal.scale)*self.factor)-1)
        bottom = min(round(.76*h), int((y+self.height*cal.scale)*self.factor)-1)
        side = min(72, (right-left)//4, (bottom-top)//3)
        if side < 16:
            raise ValueError("底图与实机地图重叠区域过小，请放大或重新对齐。")
        blocks = []
        for j in np.linspace(top, bottom-side, 4, dtype=int):
            for i in np.linspace(left, right-side, 6, dtype=int):
                patch = reference[j:j+side, i:i+side]
                if patch.std() >= 5:
                    blocks.append((float(patch.std()), int(i), int(j), patch))
        self.blocks = sorted(blocks, key=lambda b: -b[0])[:14]
        if len(self.blocks) < 3:
            raise ValueError("地标不足，请导入包含岸线、道路或建筑的较大截图。")

    def _offset(self, image):
        gray = cv2.cvtColor(cv2.resize(image, self.size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        shifts = []
        for _, x, y, patch in self.blocks:
            result = cv2.matchTemplate(gray, patch, cv2.TM_CCOEFF_NORMED)
            _, score, _, (px, py) = cv2.minMaxLoc(result)
            if score >= .68:
                shifts.append((px-x, py-y))
        if len(shifts) < 3:
            raise ValueError("地标匹配不足，请检查地图缩放档和底图对齐。")
        points = np.array(shifts)
        groups = np.max(np.abs(points[:, None] - points[None, :]), axis=2) <= 4
        best = groups[np.argmax(groups.sum(axis=1))]
        if best.sum() < 3 or best.sum()*2 <= len(points):
            raise ValueError("地图地标位移不一致，请重新校准。")
        return np.median(points[best], axis=0) / self.factor

    def locate(self, image: np.ndarray, *, calibrating=False) -> Pose2D:
        cal = self.cal
        h, w = image.shape[:2]
        ratio = h/cal.frame_height
        if abs(w/cal.frame_width/ratio - 1) > .015:
            raise ValueError("游戏窗口宽高比已改变，请重新校准。")
        shift = self._offset(image)
        if calibrating and np.linalg.norm(shift) > cal.frame_height*.018:
            raise ValueError("地标尚未对齐，请拖动底图使两条岸线重合。")
        origin = np.array(cal.origin) + shift
        mask = _arrow_mask(image, cal.hsv)
        mask[:round(h*.08)] = mask[round(h*.87):] = 0
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hits = []
        for c in contours:
            if not .58 <= cv2.contourArea(c) / (self.area*ratio**2) <= 1.6:
                continue
            c = cv2.approxPolyDP(c, .65*ratio, True)
            if cv2.contourArea(c) < 5:
                continue
            x, y = (_center(c)/ratio - origin)/cal.scale
            if not (0 <= x < self.width and 0 <= y < self.height):
                continue
            shape = _shape(c)
            errors = np.array([cv2.countNonZero(cv2.bitwise_xor(shape, rot)) for rot in self.rotations])
            index = int(errors.argmin())
            # 圆形标记或对称图案无法给出可靠朝向。
            runner_up = np.roll(errors, -index)[9:-8].min()
            if errors[index] > 155 or runner_up < errors[index]+18:
                continue
            yaw = wrap_angle_deg(cal.yaw + index*5)
            hits.append(Pose2D(float(x), float(y), yaw, 1-errors[index]/720., "river_map"))
        hits.sort(key=lambda pose: -pose.confidence)
        if not hits or (len(hits) > 1 and hits[0].confidence-hits[1].confidence < .09):
            raise ValueError("未识别到唯一的玩家方向箭头，请确认箭头清晰、无遮挡。")
        return hits[0]
