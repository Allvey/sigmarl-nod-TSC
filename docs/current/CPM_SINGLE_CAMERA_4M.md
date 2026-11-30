# 中央 4×4 m 路口与单相机

默认启动配置为 `jetauto_cpm_camera_crop_4m_single.json`，继承原稀疏标线场景。
场地裁剪为 map X、Y 均为 −2～2 m，保持原 CPM 三倍比例、0.45 m 车道宽和 JetAuto 尺寸。

| 项目 | 设置 |
|---|---|
| 相机数量 | 1 台 OS05A10 5MP USB Camera (A) 简化模型 |
| 安装坐标 | `(0, -2.6, 2.5)` m，南侧场地边缘之外 0.6 m |
| 镜头注视点 | `(0, -0.9, 0)` m，相对水平向下约 55.8° |
| 相机输出 | 2592×1944、15 fps |
| 仿真水平视场 | 约 83.4°，沿用原配置，没有扩大镜头视场 |
| 四个地面 Tag 中心 | `(±1.75, ±1.75)` m，黑边边长 0.20 m |
| 车辆 Tag 平面 | 地面以上约 0.35 m，原高度补偿保持有效 |
| 实体标线 | 黄色虚线、真实道路外沿白线、在距中心 1.25 m 处终止的引道中分线 |

```bash
# 默认已使用 4 m 单相机
bash deployment/gazebo/launch_jetauto.sh gui
bash deployment/gazebo/launch_jetauto.sh check
bash deployment/gazebo/launch_jetauto.sh camera-view

# 在另一个终端使用相机策略
bash deployment/gazebo/launch_jetauto.sh policy --state-source camera --duration 5
```

`check` 必须在唯一一路相机图像中检出四个地面 Tag 和所有车辆 Tag。
显示窗口左侧标记 SINGLE CAMERA；右侧仍为已知 CPM 地图和实际送入模型的相机估计状态。

该姿态在理想投影下，四个地面 Tag（含白色静区）距图像边缘最小约 193 px；
地面 4×4 m 的四角也落在图像内。自动几何检查还沿全部 24 条路口路线采样车顶 Tag 的完整方框，
检查入镜余量与投影像素大小。地面区域覆盖不等同于其上方任意高度都覆盖，车辆应在已检查的道路内运动。

Gazebo 的实际解码与闭环测试记录保存在 `outputs/current/cpm_mixed/single_camera_4m_validation/`。
几何入镜检查不模拟运动模糊、畸变、曝光或人为遮挡；实物仍需测量和标定。

旧的 5×5 m 双相机配置保留，切换时先停止当前场景：

```bash
bash deployment/gazebo/launch_jetauto.sh stop
bash deployment/gazebo/launch_jetauto.sh gui --config jetauto_cpm_camera_crop.json
```
