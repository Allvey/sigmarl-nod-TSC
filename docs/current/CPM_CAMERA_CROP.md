# 中央 5×5 m 路口与 2.5 m 高双相机

当前默认已切换为 [中央 4×4 m 单相机场景](CPM_SINGLE_CAMERA_4M.md)。
本文记录保留的双相机对照配置：`deployment/gazebo/config/jetauto_cpm_camera_crop.json`。
它继承原 JetAuto / CPM 配置，**裁剪现有三倍地图的中央区域，不再次缩放道路或车辆**。

| 项目 | 当前设置 |
|---|---|
| 物理范围 | map 坐标 X、Y 均为 −2.5～2.5 m |
| 地图空间比例 | 保留原来的 3 倍 |
| 单车道宽 | 0.45 m |
| JetAuto 标称外廓 | 0.302×0.26 m，4 台 |
| 速度上限 / 决策间隔 | 0.5 m/s / 0.30 s |
| 入口出生 | 从裁剪路线的入口向内 0.55～1.30 m 随机采样 |
| 路线终点 | 裁剪边界前 0.4 m 附近停车，保留车身余量 |
| 地面 Tag | 中央区域四角内侧，各 0.20 m |
| 实体标线 | 稀疏样式：黄色虚线、实际道路外沿白线、路口外引道中分线 |

渲染时，原有道路和标线的每个三角形在裁剪边界处做几何裁剪。
原始 104 个 lanelet、训练坐标和参考点数据保持原尺度；策略仍使用原 CPM 的原生观测参考线，
部署可视化、进度和终点使用其位于裁剪区域内的部分。不会把外围环道压缩进 5×5 m 场地。

## 相机布置

| 相机 | 安装位置（m） | 注视点（m） | 话题 |
|---|---|---|---|
| camera 0 | (0, −1.9, 2.5) | (0, 0, 0.35) | `/overhead_camera/image_raw` |
| camera 1 | (0, 1.9, 2.5) | (0, 0, 0.35) | `/overhead_camera_1/image_raw` |

两台都在物理高度 2.5 m，斜向俯视；0.35 m 是当前车顶 Tag 高度。
相机光学坐标系由同一份传感器姿态生成，不再使用高空垂直俯视的固定 TF。
Gazebo 模型列表中可见 `OS05A10_camera_0`、`OS05A10_camera_1`，可双击定位并放大查看。
外观按厂家公布的 25×25×22.1 mm 制作绿色 PCB、镜头、固定孔、USB Type-C 和排针接口，
是原生 SDF 几何构成的简化模型，不是厂家 CAD。外观以真实尺寸显示，不会为了显眼而放大；
仅有视觉几何，不增加碰撞障碍，镜头前端与原传感器位置重合，拍摄方向一致。
可复用模型位于 `deployment/gazebo/models/os05a10_usb_camera_a/`，
构建源为 `deployment/gazebo/os05a10_model.py`。
初始分辨率 2592×1944、15 fps，暂以 **96° 对角视场角假设**换算水平视场角约 83.4°。
这里用于覆盖原型测试，不能视为已经标定的 OS05A10 实物型号：购买型号实际的水平/垂直
视场角、镜头畸变、曝光与传输延迟，须在拿到相机后测量和替换。当前 Gazebo 相机为无畸变模型。

一次实测中，camera 0 看见 Tag 2、3、10、11、12；camera 1 看见 0、1、10、12、13，
两路合计识别全部四个地面 Tag 和四个车顶 Tag。这是特定初态的检测结果，不是整个运行过程
都能持续识别的保证。两路输出现已接入 [相机定位策略输入](CAMERA_POLICY_INPUT.md)，
默认策略使用车顶 Tag 的位置、航向与图像估计速度；真值仅用于显式对照模式或独立评分。

## 稀疏地面标线

`map.marking_style=sparse_junction` 采用批准的简化铺设方式：

- 保留原有黄色虚线，线宽 0.025 m，虚线长 0.18 m、间隔 0.12 m。
- 白色外沿从原 lanelet 路面的整体外轮廓提取，避免将内部转弯边界画成实体线。
- 四条引道中分线在距中心 1.25 m 处终止；路口内部不画交叉白线，裁剪出口不画横向封口线。
- `map.show_policy_references=false`：彩色导航路径只在 `camera-view` 调试图中显示。
  稀疏场景拒绝向 Gazebo 注入参考线，`references --clear` 仍可用于清除已有辅助模型。

生成器在元数据 `physical_markings` 中单独保存实际涂装；`cpm_map.json` 保留原始 104 个 lanelet、
道路可行驶区域和全部规划路线。`camera-view` 的地图底图与 Gazebo 使用同一份实际涂装定义。
边界提取对相交/重叠线段先切分，再检测道路两侧的可行驶性；不通过修改路网或道路保护来隐藏白线。
旧完整路网配置继续使用原标线，可显式选择 `--config jetauto_cpm_policy.json`。

标定/覆盖核对还检查了地面和 0.35 m 高 Tag 平面上的 47×47 个中心点网格，
在 X、Y∈[−2.3,2.3] 的区域内，两路联合投影均落入图像；此检查只针对点视野，不模拟
完整 Tag、遮挡、运动模糊或定位精度。不能据此声称厘米级真实定位。

## 使用

```bash
bash deployment/gazebo/launch_jetauto.sh gui
bash deployment/gazebo/launch_jetauto.sh check
bash deployment/gazebo/launch_jetauto.sh policy --state-source camera --duration 5
```

第二、第三条在另一个终端执行。`check` 读取两台相机，保存各自的带 Tag 标注图，
按两路检测结果的并集判断 Tag 可见性。

```bash
# 只换一组入口位置
bash deployment/gazebo/launch_jetauto.sh reset

# 切回完整路网与高空相机：先 stop，再显式选择旧配置
bash deployment/gazebo/launch_jetauto.sh stop
bash deployment/gazebo/launch_jetauto.sh gui --config jetauto_cpm_policy.json
```

Gazebo 定位暂使用已知内外参并补偿车顶 Tag 高度，不进行人工标定。实物部署仍需标定内参/畸变，
再通过已知地面 Tag 求相机外参；当前仿真定位精度不能代表真实相机精度。
