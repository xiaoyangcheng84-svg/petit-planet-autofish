# 可选 ONNX 深度学习模型目录

参考 BetterGI (YOLOv8) 与 MaaPetit 的离线 AI 鱼影检测架构，本项目已内置 `onnxruntime` 通用 YOLO 检测封装 (`src/petit_fish/vision/recognizers.py`)。

如果你训练或获取了针对《星布谷地》水面的 YOLOv8 / YOLO11 ONNX 模型：
1. 将模型文件放入本目录，例如 `assets/models/petit_fish_shadow.onnx`。
2. 类别约定示例：`class 0 = 普通鱼影`，`class 1 = 金边稀有鱼影`（可在 `fish_shadow.onnx_gold_class_ids` 中调整）。
3. 在 `config/settings.yaml` 或你的 Profile YAML 中设置 `fish_shadow.onnx_model_path: assets/models/petit_fish_shadow.onnx`。

未放置模型时，系统默认采用高速传统 CV 鱼影 + 金边光效检测管线，无需额外下载即可开箱即用。
