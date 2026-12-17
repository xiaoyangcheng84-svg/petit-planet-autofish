# 世界参考大地图目录（BGI 小地图定位底图）

自动寻路的 `map_match` 定位模式会将游戏右上角小地图实时匹配到本目录下的大地图底图，从而解算当前世界坐标 `(X, Y)`：

- `sim_coast_map.png` — 内置仿真海岸世界地图（启动仿真演练或寻路测试时自动生成）
- 实机使用时：你可以截取《星布谷地》游戏内全岛/海岸大地图拼接图放入本目录，并在 `config/profiles/<你的预设>.yaml` 中指定：
  ```yaml
  navigation:
    map_image_path: assets/maps/my_island_map.png
    minimap_world_span: 220.0
  ```
- 如果暂时没有大地图底图，也可以把 `navigation.localizer_backend` 设为 `odometry`（免底图视觉里程计）或 `beacon`（3D 导航信标视觉追踪模式）。
