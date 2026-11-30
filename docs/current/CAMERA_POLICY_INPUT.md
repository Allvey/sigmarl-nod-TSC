# 相机定位输入接入冻结策略

当前默认为 [中央 4×4 m 单相机场景](CPM_SINGLE_CAMERA_4M.md)，相机高度 2.5 m，唯一画面中可见四个地面 Tag。
下述定位与显示同时支持单相机和历史双相机配置。

默认 `policy` 已切换为 **camera**：

```text
相机 image_raw + CameraInfo + 已知相机外参
  → AprilTag 36h11 解码（车辆 ID 10～13）
  → 车顶 Tag 高度平面上的 map 位置、航向
  → 连续图像位置估计车体速度、角速度
  → 图像历史插值，对齐四车时间戳
  → /car_N/camera_odometry
  → 原 32 维观测 / NOD / reward7.38 Actor
  → controller/world_cmd_vel
```

Actor 权重、观测维度和比例映射不变；输入仍是数值状态，不是直接输入图像的视觉网络。
车道边界和参考路线仍取自已知 CPM 地图，并依据相机定位计算相对特征，尚未从彩色标线重建地图。

## 运行

项目根目录终端 1（已有同配置 Gazebo 时可以跳过）：

```bash
bash deployment/gazebo/launch_jetauto.sh gui
```

终端 2：

```bash
# 首先短时观察，默认就是 camera；自动启动和停止定位进程
bash deployment/gazebo/launch_jetauto.sh policy --duration 5

# 明确写出来源，较长运行可能触发原有碰撞/道路保护
bash deployment/gazebo/launch_jetauto.sh policy --state-source camera --duration 10

# 查看状态、主动停车
bash deployment/gazebo/launch_jetauto.sh policy-status
bash deployment/gazebo/launch_jetauto.sh policy-stop

# 仅用于明确的对照实验：此参数才会订阅真值
bash deployment/gazebo/launch_jetauto.sh policy --state-source ground_truth --duration 5
```

`policy` 会先重新随机出生，然后启动定位、主机推理器及控制端。不要同时手动运行另一个定位节点。
日志为 `deployment/gazebo/runtime/ros2/camera_localization.log`、`camera_status.json`、
`camera_trace.jsonl`、`policy_status.json`。策略 manifest/status 的 `state_source` 必须为 `camera`。

单独检查静态定位（此模式不控制车辆）：

```bash
# 终端 2：定位最多运行 60 秒墙钟时间
bash deployment/gazebo/launch_jetauto.sh vision --max-wall 60
# 终端 3：独立只读评分，使用真值作误差对照，不向策略发送数据
bash deployment/gazebo/launch_jetauto.sh vision-check --duration 20
# 在运行 policy 前停止手动启动的定位
bash deployment/gazebo/launch_jetauto.sh vision --stop
```

评分输出 `runtime/ros2/camera_accuracy.json` 和 `.samples.json`。评分时间为墙钟秒，策略时长为仿真秒。

## 实时显示相机与实际模型输入

Gazebo 启动后，另开终端执行：

```bash
bash deployment/gazebo/launch_jetauto.sh camera-view
```

再在另一个终端执行 `policy --state-source camera --duration 5`，窗口会显示三栏：

1. 当前配置的原始 `image_raw`（默认一路），附图像时间戳与年龄。
2. 通过相机内外参投影到地面 `z=0` 的俯视图。道路颜色/标线来自图像本身；
   高于地面的机器人和 Tag 在这里可能有重影，不能直接拿重影位置作车辆定位。
3. 实际 Actor 输入状态的示意图：已知 CPM 车道地图、车辆外廓、航向箭头和各车短期参考点。
   下方显示位置、航向，以及选中车辆转换到训练坐标后的数值和实际 32 维归一化观测。

按 `1`～`4` 切换车辆，`Q` / `Esc` 关闭。窗口不发布车辆控制指令，不订阅真值。
右侧来自 `/policy_bridge/model_input`；控制端只在收到并校验推理响应后，发布本次请求的状态与
对应响应中的观测、参考点，未用最新里程计代替实际提交给 Actor 的那一帧。
当前请求时间和 `seq` 会显示在图上；相机画面与策略决策频率不同，应根据时间戳理解差异。

正常停车后，右侧保留 **LAST INPUT (policy stopped)**，不再标为实时输入。
每次随机重置时清除旧场景输入，等待新的策略快照。

```bash
# 无窗口运行，保存最新预览；duration 是墙钟秒
bash deployment/gazebo/launch_jetauto.sh camera-view --headless --duration 30
```

最新预览为 `runtime/ros2/camera_input_display.png`；最后一张策略运行中的预览保存在
`camera_input_live.png`，同名 `.json` 是该图的精确模型输入快照。
`model_input_snapshot.json` 保存最后一次策略输入。右侧道路仍为已知地图，**尚未从图像提取车道边界**。

## 实现与保护

- `camera_localization.py` 是无 ROS 的投影、融合、速度估计和时间插值核心；
  `ros2/camera_localization.py` 只订阅图像、CameraInfo 和 `/clock`，不订阅车体真值、里程计或控制指令。
  车辆配置只读取 Tag 身份和尺寸，不读取出生位姿。
- 当前使用 Gazebo 已知光学外参和 CameraInfo 内参，没有进行实物标定。
  投影落在 **0.35 m 车顶平面**，不是地面；Tag 中心与车辆参考点 XY 重合，Tag +X 与车头一致。
  实车 Tag 偏移、安装高度、相机内外参变化后都需要重新测量。
- 首次全分辨率搜索；跟踪时根据上一帧图像估计的位置裁出原始分辨率 ROI，每次必须重新解码 Tag。
  时间不同的两路图像不直接平均位姿；同一时刻的视角按角点拟合质量融合。
  各车图像历史插值到共同的过去时刻，绝不外推未观测位置。
- 速度由连续图像差分/回归获得，有约一个图像间隔的滞后，不能等同于瞬时真值速度。
  启动/重新捕获需要至少三次有效观测。角点尺寸不符、相机间位姿冲突和异常跳变会被拒绝。
- 过期图像结果不发布；控制端校验四车同时间戳批次、状态年龄（0.35 s 仿真时间）和
  到达时间（0.5 s 墙钟时间）。定位中断或超时停车，**不自动回退真值**。
  原有全车身道路检查与预测碰撞保护保留。
- 相机丢失后 `stop_verified` 可能为 `false`：表示无法通过相机确认停车，不代表程序能以旧观测确认安全。
  仿真测试可独立读取真值核实，但这些数据不会反馈控制。

## 2026-11-30 验证记录

`outputs/current/cpm_mixed/camera_input_validation/` 保存元数据、manifest、控制/图像轨迹和独立评分。

| 测试 | 结果 |
|---|---|
| 静态四车 | 每车 145 个评分样本；位置 RMSE 0.12～2.50 mm，航向 RMSE 0.007～0.102° |
| 最终版四车 5 s 闭环 | 15 次决策，正常到时，无故障，`stop_verified=true` |
| 5 s 闭环运动段 | 位置 RMSE 1.12～1.98 mm；速度 RMSE 0.048～0.064 m/s |
| 该轮整个采集窗口的输入延迟 | 均值约 53 ms，最大约 107 ms（仿真时间） |
| 更长随机初态测试 | 29 次决策后预测到 `car_0/car_3` 接触而停车；不能声称已稳定通行 |
| 停止相机节点 | 状态过期导致策略退出，无真值回退；独立真值验证四车已停止 |
| 自动检查 | 30 项相机几何、解码方向、速度/时间插值及原场景测试通过 |

这些精度来自无畸变、无运动模糊的理想渲染。OS05A10 实物的曝光、滚动快门、USB 延迟、
镜头畸变和安装误差尚未模拟。现有旧权重加上 JetAuto 外廓、速度估计滞后及有限场地终点停车，
仍可能触发保护；完成相机接入不等于策略避碰性能已经通过验证。
