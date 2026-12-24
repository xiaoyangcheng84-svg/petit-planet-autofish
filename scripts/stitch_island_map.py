"""《星布谷地》多张俯视大地图截图无缝拼接工具（C++ 多子块模板匹配 + 全局最小二乘平差 + 暗角加权羽化）。"""

from __future__ import annotations

from pathlib import Path
import sys

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from petit_fish.vision.roi import imread_unicode, imwrite_unicode


def build_ui_clean_mask(h: int, w: int) -> np.ndarray:
    """屏蔽大地图界面固定 UI（标题栏、左侧缩放条、底部友邻栏、右上角关闭与快照通知）。"""
    mask = np.ones((h, w), dtype=np.uint8) * 255
    mask[: int(h * 0.11), :] = 0
    mask[int(h * 0.72) :, :] = 0
    mask[:, : int(w * 0.09)] = 0
    mask[: int(h * 0.22), int(w * 0.79) :] = 0
    mask[:, int(w * 0.96) :] = 0
    return mask


def _extract_clean_crop(img: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, int, int]:
    ys, xs = np.nonzero(mask)
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    return img[y1:y2, x1:x2], x1, y1


def estimate_pair_translation_fast(
    img_a: np.ndarray,
    img_b: np.ndarray,
    mask: np.ndarray,
) -> tuple[float, float, float]:
    """用多子块 C++ cv2.matchTemplate 快速求 img_b 相对 img_a 的平移 (dx, dy) 及置信度。"""
    ca, _, _ = _extract_clean_crop(img_a, mask)
    cb, _, _ = _extract_clean_crop(img_b, mask)
    ch, cw = ca.shape[:2]

    # 高通去除边缘暗角影响，保留方块地形边线和色彩差异
    def _prep(bgr: np.ndarray) -> np.ndarray:
        f = bgr.astype(np.float32)
        lp = cv2.GaussianBlur(f, (61, 61), 0)
        return np.clip((f - lp) + 128.0, 0, 255).astype(np.uint8)

    pa = _prep(ca)
    pb = _prep(cb)

    # 从 img_b 均匀切出 4x3 个带重叠子块（只保留纹理足够的块），在 img_a 中用 C++ matchTemplate 搜索
    pw, ph = cw // 3, ch // 3
    votes: list[tuple[float, float, float]] = []
    for r in range(3):
        for c in range(3):
            bx = int(c * (cw - pw) / 2)
            by = int(r * (ch - ph) / 2)
            # 避开右上角快照弹窗区
            if bx + pw > int(cw * 0.78) and by < int(ch * 0.22):
                continue
            patch = pb[by : by + ph, bx : bx + pw]
            # 跳过纯海水纹理不足块
            if float(np.std(patch)) < 9.5:
                continue
            res = cv2.matchTemplate(pa, patch, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            if float(max_val) >= 0.48:
                dx = float(max_loc[0] - bx)
                dy = float(max_loc[1] - by)
                votes.append((dx, dy, float(max_val)))

    if not votes:
        return 0.0, 0.0, 0.0

    # 寻找一致性最高的平移簇（容差 18px，兼容轻微 3D 俯视透视差）
    best_cluster: list[tuple[float, float, float]] = []
    best_weight = 0.0
    for vx, vy, _ in votes:
        cluster = [v for v in votes if np.hypot(v[0] - vx, v[1] - vy) <= 18.0]
        w_sum = sum(v[2] for v in cluster)
        if w_sum > best_weight:
            best_weight = w_sum
            best_cluster = cluster

    if not best_cluster:
        return 0.0, 0.0, 0.0

    dx = float(np.median([v[0] for v in best_cluster]))
    dy = float(np.median([v[1] for v in best_cluster]))

    # 在原彩色图重叠区域做最终颜色 + 梯度相关性交叉验证
    ix, iy = int(round(dx)), int(round(dy))
    ax1, ay1 = max(0, ix), max(0, iy)
    ax2, ay2 = min(cw, cw + ix), min(ch, ch + iy)
    if (ax2 - ax1) < 110 or (ay2 - ay1) < 90:
        return 0.0, 0.0, 0.0
    bx1, by1 = ax1 - ix, ay1 - iy
    bx2, by2 = ax2 - ix, ay2 - iy

    va = ca[ay1:ay2, ax1:ax2].astype(np.float32)
    vb = cb[by1:by2, bx1:bx2].astype(np.float32)
    col_mad = float(np.mean(np.abs(va - vb)))

    ha = pa[ay1:ay2, ax1:ax2].astype(np.float32) - 128.0
    hb = pb[by1:by2, bx1:bx2].astype(np.float32) - 128.0
    ncc = float(np.sum(ha * hb) / (np.linalg.norm(ha) * np.linalg.norm(hb) + 1e-6))

    if ncc < 0.36 or col_mad > 32.0:
        return 0.0, 0.0, 0.0

    score = ncc * (1.0 - col_mad / 90.0) * (1.0 + 0.15 * len(best_cluster))
    return dx, dy, float(score)


def stitch_map_images(image_paths: list[Path], output_path: Path) -> tuple[np.ndarray, list[tuple[str, float, float]]]:
    imgs = []
    names = []
    for p in sorted(image_paths):
        img = imread_unicode(p)
        if img is not None:
            imgs.append(img)
            names.append(p.name)

    if not imgs:
        raise ValueError("未读取到有效截图")

    h, w = imgs[0].shape[:2]
    mask = build_ui_clean_mask(h, w)
    n = len(imgs)

    edges: list[tuple[int, int, float, float, float]] = []
    for i in range(n):
        for j in range(i + 1, n):
            dx1, dy1, s1 = estimate_pair_translation_fast(imgs[i], imgs[j], mask)
            dx2, dy2, s2 = estimate_pair_translation_fast(imgs[j], imgs[i], mask)
            # 取两个方向中更优的结果，注意反向符号取负
            if s2 > s1:
                dx, dy, score = -dx2, -dy2, s2
            else:
                dx, dy, score = dx1, dy1, s1
            if score >= 0.28:
                edges.append((i, j, dx, dy, score))
                print(f"Pair ({i}:{names[i][-12:-4]}) <-> ({j}:{names[j][-12:-4]}): dx={dx:+.1f}, dy={dy:+.1f}, score={score:.3f}")

    if not edges:
        raise RuntimeError("未能找到足够高置信的重叠对")

    adj: dict[int, list[tuple[int, float, float, float]]] = {i: [] for i in range(n)}
    for i, j, dx, dy, score in edges:
        adj[i].append((j, dx, dy, score))
        adj[j].append((i, -dx, -dy, score))

    visited: set[int] = set()
    best_comp: list[int] = []
    for start in range(n):
        if start in visited:
            continue
        comp = []
        q = [start]
        visited.add(start)
        while q:
            u = q.pop(0)
            comp.append(u)
            for v, _, _, _ in adj[u]:
                if v not in visited:
                    visited.add(v)
                    q.append(v)
        if len(comp) > len(best_comp):
            best_comp = sorted(comp)

    print(f"连通拼接图数: {len(best_comp)}/{n} -> {best_comp}")
    idx_map = {node: k for k, node in enumerate(best_comp)}
    m = len(best_comp)

    rows_a = []
    rhs_x = []
    rhs_y = []
    anchor = np.zeros(m, dtype=np.float64)
    anchor[0] = 100.0
    rows_a.append(anchor)
    rhs_x.append(0.0)
    rhs_y.append(0.0)

    for i, j, dx, dy, score in edges:
        if i in idx_map and j in idx_map:
            row = np.zeros(m, dtype=np.float64)
            wt = score ** 2
            row[idx_map[j]] = wt
            row[idx_map[i]] = -wt
            rows_a.append(row)
            rhs_x.append(dx * wt)
            rhs_y.append(dy * wt)

    A = np.vstack(rows_a)
    xs, *_ = np.linalg.lstsq(A, np.array(rhs_x), rcond=None)
    ys, *_ = np.linalg.lstsq(A, np.array(rhs_y), rcond=None)
    xs -= xs.min()
    ys -= ys.min()

    ys_m, xs_m = np.nonzero(mask)
    mx1, mx2 = int(xs_m.min()), int(xs_m.max()) + 1
    my1, my2 = int(ys_m.min()), int(ys_m.max()) + 1

    dist_map = cv2.distanceTransform((mask > 0).astype(np.uint8), cv2.DIST_L2, 5)
    weight_2d = np.power(dist_map / max(1.0, float(dist_map.max())), 2.4).astype(np.float32)

    canvas_w = int(np.ceil(xs.max() + w)) + 4
    canvas_h = int(np.ceil(ys.max() + h)) + 4
    acc_img = np.zeros((canvas_h, canvas_w, 3), dtype=np.float32)
    acc_wt = np.zeros((canvas_h, canvas_w), dtype=np.float32)

    placements: list[tuple[str, float, float]] = []
    for k, node in enumerate(best_comp):
        ox = int(round(xs[k]))
        oy = int(round(ys[k]))
        placements.append((names[node], float(ox), float(oy)))
        sub_img = imgs[node][my1:my2, mx1:mx2].astype(np.float32)
        sub_wt = weight_2d[my1:my2, mx1:mx2]
        cy1, cy2 = oy + my1, oy + my2
        cx1, cx2 = ox + mx1, ox + mx2
        acc_img[cy1:cy2, cx1:cx2] += sub_img * sub_wt[:, :, None]
        acc_wt[cy1:cy2, cx1:cx2] += sub_wt

    valid = acc_wt > 1e-4
    out = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
    out[valid] = np.clip(acc_img[valid] / acc_wt[valid][:, None], 0, 255).astype(np.uint8)

    vy, vx = np.nonzero(valid)
    y0, y1 = int(vy.min()), int(vy.max()) + 1
    x0, x1 = int(vx.min()), int(vx.max()) + 1
    cropped = out[y0:y1, x0:x1].copy()

    bg_mask = acc_wt[y0:y1, x0:x1] <= 1e-4
    if np.any(bg_mask):
        cropped[bg_mask] = (46, 36, 12)

    imwrite_unicode(output_path, cropped)
    print(f"拼接完成: {output_path} ({cropped.shape[1]}x{cropped.shape[0]})")
    return cropped, placements


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("用法: python scripts/stitch_island_map.py <输入目录> <输出地图路径> [忽略文件名关键词]")
        raise SystemExit(1)
    in_dir = Path(sys.argv[1])
    out_file = Path(sys.argv[2])
    ignore = sys.argv[3] if len(sys.argv) > 3 else ""
    files = sorted(
        p for p in in_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"} and (not ignore or ignore not in p.name)
    )
    stitch_map_images(files, out_file)
