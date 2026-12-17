"""生成高清抗锯齿桌面软件图标 assets/app_icon.ico 与 assets/app_icon.png。"""

from __future__ import annotations

import math
from pathlib import Path

from PIL import Image, ImageDraw


def generate_app_icon(out_ico: Path, out_png: Path) -> None:
    size = 512
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # 1. 深空海蓝渐变圆角卡片底图
    grad = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    gd = ImageDraw.Draw(grad)
    for y in range(size):
        t = y / (size - 1)
        r = int(16 + 14 * t)
        g = int(34 + 58 * t)
        b = int(68 + 82 * t)
        gd.line([(0, y), (size, y)], fill=(r, g, b, 255))

    mask = Image.new("L", (size, size), 0)
    md = ImageDraw.Draw(mask)
    md.rounded_rectangle([24, 24, size - 24, size - 24], radius=104, fill=255)
    img.paste(grad, (0, 0), mask)

    # 外框微光描边
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle([26, 26, size - 26, size - 26], radius=102, outline=(96, 206, 255, 220), width=8)

    # 2. 水面星轨弧线与涟漪
    draw.arc([76, 260, 436, 444], start=10, end=170, fill=(102, 215, 255, 195), width=10)
    draw.arc([114, 296, 398, 424], start=12, end=168, fill=(140, 232, 255, 140), width=7)

    # 3. 闪烁星芒点缀（星布谷地主题）
    for sx, sy, sr in [(126, 124, 16), (384, 114, 12), (402, 184, 8), (112, 206, 7)]:
        draw.polygon(
            [
                (sx, sy - sr),
                (sx + sr * 0.28, sy - sr * 0.28),
                (sx + sr, sy),
                (sx + sr * 0.28, sy + sr * 0.28),
                (sx, sy + sr),
                (sx - sr * 0.28, sy + sr * 0.28),
                (sx - sr, sy),
                (sx - sr * 0.28, sy - sr * 0.28),
            ],
            fill=(255, 228, 128, 245),
        )

    # 4. 优雅的钓竿弧线与红白浮漂
    draw.arc([148, 84, 412, 340], start=190, end=312, fill=(235, 246, 255, 235), width=9)
    # 钓线垂落到浮漂
    draw.line([(316, 110), (316, 204)], fill=(225, 240, 255, 220), width=5)
    # 浮漂（红顶白底）
    draw.pieslice([286, 194, 346, 254], start=180, end=360, fill=(250, 74, 88, 255))
    draw.pieslice([286, 194, 346, 254], start=0, end=180, fill=(244, 249, 255, 255))
    draw.ellipse([286, 194, 346, 254], outline=(32, 46, 70, 255), width=5)

    # 5. 金边稀有鱼剪影（标志性视觉元素）
    fish_cx, fish_cy = 236, 336
    # 金色外光晕
    draw.ellipse([fish_cx - 98, fish_cy - 48, fish_cx + 88, fish_cy + 48], fill=(255, 204, 64, 90))
    # 鱼身
    draw.ellipse([fish_cx - 84, fish_cy - 36, fish_cx + 76, fish_cy + 36], fill=(255, 206, 68, 255))
    # 鱼尾
    draw.polygon(
        [
            (fish_cx - 72, fish_cy),
            (fish_cx - 126, fish_cy - 38),
            (fish_cx - 114, fish_cy),
            (fish_cx - 126, fish_cy + 38),
        ],
        fill=(255, 186, 48, 255),
    )
    # 鱼背鳍与鱼眼
    draw.polygon(
        [(fish_cx - 10, fish_cy - 32), (fish_cx + 16, fish_cy - 54), (fish_cx + 34, fish_cy - 28)],
        fill=(255, 224, 118, 255),
    )
    draw.ellipse([fish_cx + 34, fish_cy - 12, fish_cx + 48, fish_cy + 2], fill=(22, 34, 56, 255))
    draw.ellipse([fish_cx + 38, fish_cy - 10, fish_cx + 43, fish_cy - 5], fill=(255, 255, 255, 255))

    # 准星四角标定装饰（体现纯视觉识别工具属性）
    corner_len = 26
    for dx, dy in [(-1, -1), (1, -1), (-1, 1), (1, 1)]:
        cx = fish_cx + dx * 124
        cy = fish_cy + dy * 66
        draw.line([(cx, cy), (cx - dx * corner_len, cy)], fill=(86, 232, 165, 235), width=6)
        draw.line([(cx, cy), (cx, cy - dy * corner_len)], fill=(86, 232, 165, 235), width=6)

    # 下采抗锯齿保存 PNG 与多尺寸 ICO
    out_png.parent.mkdir(parents=True, exist_ok=True)
    img_256 = img.resize((256, 256), Image.Resampling.LANCZOS)
    img_256.save(out_png, format="PNG")
    img_256.save(
        out_ico,
        format="ICO",
        sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)],
    )


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    ico = root / "assets" / "app_icon.ico"
    png = root / "assets" / "app_icon.png"
    generate_app_icon(ico, png)
    print(f"Generated icon: {ico} & {png}")
