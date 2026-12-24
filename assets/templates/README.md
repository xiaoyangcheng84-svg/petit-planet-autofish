# 模板图资源目录

使用本工具的 **交互校准器** (`python main.py --calibrate` 或 GUI 内「校准工具」) 可以一键从游戏画面裁剪并保存以下可选模板图（PNG 格式，推荐在 1920x1080 窗口下截取，脚本会自动按当前分辨率缩放匹配）：

- `bite_indicator.png` — 鱼咬钩瞬间弹出的叹号或提示图标（在 `bite.indicator_template` 中配置）
- `settlement_badge.png` — 钓起鱼后的图鉴/渔获结算弹窗特征图标（在 `settle.popup_template` 中配置）

未配置模板图时，系统会自动使用多特征视觉算法（帧差水花 + 浮漂下沉 + 颜色阈值 + 可选 RapidOCR）完成识别。
