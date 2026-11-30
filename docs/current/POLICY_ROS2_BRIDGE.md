# reward7.38 策略接入 ROS2 / Gazebo

最新默认场景为[中央 4×4 m 路口与单相机](CPM_SINGLE_CAMERA_4M.md)，
配置 `jetauto_cpm_camera_crop_4m_single.json`。下文双相机、完整地图和局部简化路口是历史对照配置。

**当前输入已切换为相机定位**：`policy --duration 5` 自动启动当前配置的相机 Tag 定位，
输入 `/car_N/camera_odometry`，不订阅车体真值。只有显式 `--state-source ground_truth`
才使用真值。当前运行、原理与验证记录见 [相机策略输入](CAMERA_POLICY_INPUT.md)。
以下完整地图与局部路口的真值接入、车辆数量和默认参数描述保留为历史对照。

**2026-11-30 默认已恢复完整 CPM_mixed 并换为 JetAuto**：配置 `jetauto_cpm_policy.json`，4 台
0.302×0.26 m 官方 JetAuto 模型，车道宽 0.45 m，原始地图三倍缩放。默认 `gui` 与 `policy`
使用这份地图，详见[完整 CPM 场景](CPM_MIXED_GAZEBO.md)。输入是四车真值，输出为
`controller/world_cmd_vel`，包含原图坐标偏移和原生参考点采样。
车体长宽比与训练小车不同，观测和道路保护使用实际外廓；仍采用平面速度控制近似。
下文三车局部路口与 JetAuto 的尺寸、路线和验证记录属于历史对照；
要使用局部场景，需显式传入 `--config vmas_local_junction.json`。

桥接将已下载的误差尺度 NOD-DGPPO 控制检查点接到局部双车道路口。
输入为三台车辆的 Gazebo `ground_truth`，输出为各车的 `controller/cmd_vel`。
Actor、消息网络和 NOD 使用保存权重进行确定性推理，不执行训练，也不使用规则路权队列。

当前默认场景已切换为 `vmas_local_junction.json`：48×24 cm 矩形碰撞车，
在训练坐标中的尺寸恢复为原来的 16×8 cm；JetAuto 场景仍可显式选择。
策略从场景元数据读取外廓，`policy_manifest.json` 中的 `vehicle_model`、`vehicle_size_m`
和 `footprints_model_m` 可核对此轮实际使用的模型和尺寸。下文 JetAuto 验证记录仍作为历史对照。
默认单车道已按要求从 45 cm 加宽至 67.5 cm，总路宽 1.35 m；车辆尺寸保持不变。

## 运行

在项目根目录执行。Gazebo 使用已配置的 ROS2 Humble 容器；策略使用主机已有的 `sigmarl`
Python 环境，两者通过仅本机可用、权限为 0600 的 Unix socket 交换 JSON。
无需在 Gazebo 镜像中安装 PyTorch。

```bash
# 先启动局部路口；已有仿真运行时跳过这一步
bash deployment/gazebo/launch_jetauto.sh gui
```

重复执行 `gui` 会复用本项目已经运行的同配置容器：窗口已打开时直接提示，窗口已关闭时
重新连接现有仿真，不重置车辆。不同配置会提示先停止旧场景；无窗口模式的容器需要先停止，
再用 `gui` 启动，才能获得 X11 显示挂载。

保持这个终端运行，等待场景加载后，**另开第二个终端**进入项目根目录执行：

```bash
# 首先执行真实模型控制：仿真真值输入，三车运行 10 秒仿真时间
bash deployment/gazebo/launch_jetauto.sh policy --duration 10

# 继续观察较长运行，最多 60 秒；风险保护触发时会提前停止
bash deployment/gazebo/launch_jetauto.sh policy

# 检查当前运行记录 / 停止正在运行的策略
bash deployment/gazebo/launch_jetauto.sh policy-status
bash deployment/gazebo/launch_jetauto.sh policy-stop
```

当前主线是 `Gazebo 真值 → 观测与 NOD 历史 → reward7.38 Actor → ROS2 Twist → JetAuto`。
运行策略不依赖相机 Tag 定位，也不需要先启动训练。相机与雷达可继续显示，但不会作为本版策略输入。
若只想排查通信而不发车辆指令，可选用 `policy --dry-run --duration 3`。

默认 `--maneuver configured` 保留每车配置，当前分别为 `car_0` 左转、`car_1` 右转、
`car_2` 直行。三车出生位置沿引道距中心分别为 2.10、1.75、1.95 米，
详见[局部场景配置](LOCAL_JUNCTION_GAZEBO.md)。这些路线同时用于策略观测、进度和终点判断，
可在启动输出、`policy_manifest.json` 和 `policy_status.json` 的 `vehicle_routes` 中核对。

`policy` 连接已经运行的 Gazebo 容器。若遇到 `No such object: sigmarl-jetauto-humble`，
说明需要先在第一个终端执行上述 `gui` 命令。仿真容器带有 `--rm`，停止后会被自动删除；
之后再次运行策略需要重新启动场景，不需要重建已有镜像或重新下载权重。

默认模型目录为
`checkpoints/nod_error_scale_repeat/seed5080868027432654403/02_control/`。
加载最高训练奖励的检查点及同名前缀的 JSON、NOD、Safety Value；本次为 `reward7.38`。
策略工厂还会校验所选前缀与元数据一致。Safety Value 是训练用的影子网络，不参与在线动作筛选。

可选参数：

```bash
# 指定推理解释器；也可设置 SIGMARL_POLICY_PYTHON
bash deployment/gazebo/launch_jetauto.sh policy --python /path/to/sigmarl/bin/python

# 先只让一台车运动，其余两台保持停车并继续参与观测
bash deployment/gazebo/launch_jetauto.sh policy --cars car_0 --duration 45

# 显式覆盖所有车为左转；straight/right 同样会统一覆盖，不是混合模式
bash deployment/gazebo/launch_jetauto.sh policy --maneuver left --duration 60

# 降低最高平移速度，并相应调整时间尺度
bash deployment/gazebo/launch_jetauto.sh policy --speed-limit 0.15 --duration 60
```

启动会停止已有策略、暂停规则演示，并通过 `/reset_simulation` 复位三车和仿真时间。
同一时间只允许一个策略启动器。`drive/test/reset/demo-start` 会先停止策略，避免竞争发布速度。
退出、到达全部目标或到时后停车；不会自动恢复规则演示。需要时另行执行 `demo-start`。
本版本到短引道出口后停车，不自动生成新一轮车流。

## 状态、观测与历史

ROS2 节点订阅 `/car_N/ground_truth`，要求父坐标系为 `map`，车辆参考点为
`car_N/base_footprint`；线速度按 Odometry 的子坐标系语义解释为车体速度。
节点检查有限数值、各车时间同步、状态新鲜度，以及请求和响应的序号、会话及时间戳。

主机推理器构造一个**外部状态镜像**：每帧覆盖三车位姿和测得速度，使用生成的局部路线、
当前配置车辆的外廓和训练时相同的归一化、近邻选择、32 维观测及 NOD 物理输入。
路线在训练单位中按原 CPM 地图典型采样间隔重采样。左右边界沿真实路面的外轮廓，
由入口至出口分别取左侧和右侧的连续边界链；相邻车道共享道路外边界，中央分隔线不充当路缘。
边界链包含其他引道的场地端点，不在路口内部连接虚构的单车道边界。
这与训练中使用共享边界的特征含义一致，但双车道局部路口的几何和数值分布仍与原 CPM 不同。

调用原 `ScenarioRoadTraffic` 的观测函数和原 Actor/NOD 在线路径，避免重新定义特征顺序。
推理过程中不调用 VMAS 的 `step`，不使用预测状态代替 ROS2 测量值。
NOD 的循环状态跨帧保留；新会话或时间倒退会清空历史。上一动作直接保存上一帧选用的
模型原始 `[v, δ]`；未控制或已到终点的车辆为零。不能由阻尼后的 Twist 反推动作。
传输协议为版本 2，旧协议会被拒绝。模型参数和训练地图文件保持不变。

虽然检查点由四车训练得到，Actor 与消息网络是共享参数的，三车仍各观察两个近邻，
每车输入保持 32 维。加载时按三车构造批次和 NOD 身份图，并严格校验现有权重；
不添加虚拟第四台车。车辆数量来自部署配置，不改训练用 `utilities/constants.py`。

## 空间、时间与动作单位

默认空间比例仍为 `S=3`，48×24 cm 车辆映射为训练时的 16×8 cm。
历史 45 cm 单车道映射为训练中的 15 cm；当前加宽后的 67.5 cm 单车道映射为 22.5 cm。
这是只加宽道路的实验，不能为匹配原车道宽而将 S 自动改为 4.5，否则车辆尺寸会再次失配。
保留训练归一化；实际模型车道宽与原训练车道宽分别记录到 manifest，启动时打印。
最高训练动作速度为 1 m/s，默认 Gazebo 平移上限为 0.20 m/s，采用时间比例
`T=S×1/0.20=15`：

```text
p_model = p_gazebo / S
v_model = v_gazebo × T / S
ω_model = ω_gazebo × T
Δt_gazebo = Δt_model × T = 0.05 × 15 = 0.75 s
```

策略约每 0.75 秒仿真时间更新一次；ROS2 节点按 20 Hz 墙钟发送当前指令，维持底盘看门狗。
Gazebo 变慢时不把墙钟当作模型时间。控制频率与发布频率不同。

Actor 的 `[v, δ]` 是训练自行车模型**质心处**的目标速度和虚拟转向角，单位分别为 m/s、rad。
复用 `utilities/kinematic_bicycle.py` 的 `l_f=l_r=0.08 m`：

```text
β  = atan(l_r/(l_f+l_r) × tan(δ))
f  = [v cos(θ+β), v sin(θ+β), v cos(β) tan(δ)/(l_f+l_r)]
Δq = RK4(f, Δt_model)
v_world_next_model = Δq_xy / Δt_model − drag × v_world_measured_model
ω_next_model       = Δq_θ  / Δt_model − drag × ω_measured_model
v_world_gazebo = S/T × v_world_next_model
ω_gazebo       = ω_next_model / T
```

`drag` 从构造的原训练 World 读取，当前为 0.25，且只支持原环境的单子步设置。
VMAS 先用旧速度计算力，再在积分阶段施加阻尼，因此下一步速度包含上式中的减项。
直行速度动作 1 的稳态归一化速度约为 0.8，而不是 1；默认对应约 0.16 m/s。
每个策略间隔保持世界坐标速度，20 Hz 心跳根据当前航向转为 JetAuto `base_footprint` 的 Twist，
避免将离散世界速度误当成随车体旋转的恒定速度。先复现 VMAS 的最大线速度限制，
再按实际平移与各分量上限整体限幅；Gazebo 保留真实底盘的加速度限制，因此瞬态仍非完全等价。
虚拟轴距用于复现策略的运动学语义，不表示 JetAuto 的实测轴距。
传入观测的实际车长宽除以 S；它与训练小车的长宽比例仍有差别，新道路也属于简化几何，
因此这里验证的是闭环迁移链路，通行性能需要在新场景中单独测量。

## 停车条件与输出

节点对状态超时、推理超时、非法动作、运行中复位、车辆外廓出路面，以及短时预测车车接触
执行锁存停车并结束本轮。原底盘还保留 0.35 秒命令超时和加速度限制。
接触检查包含当前速度的制动过渡，采用矩形外廓及短时速度外推；它是额外的仿真停车保护，
不是完整碰撞避免控制器。保护触发会记录为 `fault`，不能计为策略自主通行成功。
出路面时 `guard_details` 保存触发时的位置、航向和越界角点；车辆中心在路内时，旋转后的角点仍可能越界。
推理响应还保存实际 32 维 `observations` 和 `reference_points_model`，可与动作和运动轨迹一起核对。

```text
deployment/gazebo/runtime/ros2/policy_manifest.json  检查点 SHA256、场景校验、观测维度和尺度
deployment/gazebo/runtime/ros2/policy_status.json    活动状态、指令、测量、完成车辆、停车原因
deployment/gazebo/runtime/ros2/policy_trace.jsonl    每帧请求、原始策略动作、NOD 诊断与最终速度
deployment/gazebo/runtime/ros2/policy_worker.log     主机推理日志
deployment/gazebo/runtime/ros2/policy_bridge.log     ROS2 接口日志
```

这些运行文件会被下一次策略运行替换，需要保留实验记录时先复制完整目录。
当前输入明确为仿真真值；俯拍 Tag 定位、延迟和测量噪声尚未接入这条桥接。

## 检查

几何、传输协议和动作单位检查使用系统 Python；检查点集成使用主机推理环境：

```bash
/usr/bin/python3 -m unittest discover -s deployment/gazebo/tests -v
/home/allvey/anaconda3/envs/sigmarl/bin/python -m unittest discover \
  -s deployment/gazebo/tests -p 'test_policy*.py' -v
```

检查点集成测试覆盖实际权重加载、有限观测、NOD 在线交互、历史重置、参数冻结，
并阻止推理期间调用 VMAS 物理步进。

原生动力学对照（需 `sigmarl` 环境）：

```bash
/home/allvey/anaconda3/envs/sigmarl/bin/python -m unittest discover \
  -s deployment/gazebo/tests -p test_native_dynamics.py -v
```

该测试直接执行 VMAS `KinematicBicycle.process_action` 与 `World.step`，覆盖三种初始航向、
非零初始速度、直行、转弯、倒车和零动作，共 150 步，逐步核对位姿及速度。

2026-11-26 最初对称直行布置的运行验证：

- 3 秒 dry-run：四帧推理完成，没有发布速度指令。
- 5 秒四车闭环：七帧推理，四台车各移动约 0.85 米，最高指令速度约 0.196 m/s，
  推理计算最长约 17 ms；到时停止且四车测量速度满足停稳阈值。
- 强制终止本轮推理子进程：ROS2 检测到连接断开，锁存故障并确认四车停稳。
- `policy-stop`：四车停稳，主机与 ROS2 策略进程正常退出。
- 较长的四车测试约在第十八帧触发 `car_2/car_3` 预测接触保护；单车测试约在第二十一帧
  触发外廓出路面保护，停稳验证通过。**这些不是路口通行成功结果**，表明旧权重在本简化场景
  仍需适配或微调；不能因桥接已运行而认为策略已经完成仿真迁移。

各轮记录分别保存在 `runtime/ros2/policy_validation/` 的 `four_car_short`、`worker_disconnect`、
`operator_stop`、`four_car_guard` 和 `single_car_guard` 子目录中。

历史四车布置改为混合路线和非对称起点后，已核对 Gazebo 复位位置、策略路径及各车终点一致。
本轮四车实际运行完成 9 次推理后，`car_0` 触发出路面保护，四车停稳；记录位于
`runtime/ros2/policy_validation/mixed_asymmetric/`。这轮验证证明配置已生效，不表示模型完成通行。

按实际硬件数量改为三车后，已严格加载同一 `reward7.38` 权重，并验证观测为 `1×3×32`。
三车 10 秒运行完成 14 次推理、无故障、到时停稳，记录在 `policy_validation/three_car_short/`。
较长运行在第 19 次推理后触发 `car_2` 出路面保护，记录在 `policy_validation/three_car_probe/`，
包含触发角点与指令跟踪误差。这是下述动力学和边界修正之前的结果。

### 2026-11-27 修正后的验证

已接入原生 RK4/World 阻尼、世界坐标速度保持、上一原始动作，以及真实共享道路外边界。
保留三车、非对称起点、混合转向、实际 JetAuto 外廓和原停车保护；使用同一 `reward7.38` 权重。
系统 Python 检查 43 项（7 项因无 Torch/VMAS 跳过）；推理环境的策略检查 15 项和原生动力学对照 1 项通过。

| 实验 | 结果 |
| --- | --- |
| 三车同时执行，60 秒预算 | 32 帧后 `car_0` 越界，三车停稳；约 24 秒有效运行，未完成通行 |
| 三车重复实验，60 秒预算 | 33 帧后仍为 `car_0` 越界，三车停稳；结果可重复 |
| 仅控制 `car_0`，其余两车静止且保留在观测中 | 36 帧完成左转路线并停稳；约 27 秒，最大参考线偏差 6.85 cm |
| 同几何、外廓、起点和权重，改用原生 VMAS World 闭环 | 31 步后 `car_0` 同样倒车越界，等效物理时间 23.25 秒；不经过 Gazebo 执行器或 ROS2 通信 |

三车实验中，`car_2` 的最大参考线偏差分别为 3.95 和 3.54 cm，相比此前越界时约 12.2 cm 有明显改善。
但 `car_0` 在交互期间输出负速度并转偏，最终角点越界；`car_1` 后段偏差也增大，整轮没有车辆完成路线。
单车左转成功和原生 VMAS 复现失败，支持继续排查**同场景下的多车策略迁移**，不能将剩余问题只归因于 ROS2。
这也不证明新边界数值分布与原训练地图完全一致；目前尚未开展本场景微调。

记录位于 `runtime/ros2/policy_validation/` 下的 `before_native_boundary_fix`、`native_boundary_fix`、
`native_boundary_repeat`、`native_boundary_single_left` 和 `native_world_closedloop`。
各 Gazebo 记录含原始请求/动作、测量轨迹、停车状态，分析目录含 `metrics.json` 与 `trajectory_comparison.png`；
首轮另存有实际俯拍画面 `camera_tags.png`。VMAS 对照目录包含实验脚本 `experiment.py`、原始轨迹和 `result.json`。

可重新绘图（系统 Python 有 matplotlib）：

```bash
/usr/bin/python3 deployment/gazebo/analyze_policy_run.py \
  deployment/gazebo/runtime/ros2/policy_validation/native_boundary_repeat \
  --baseline deployment/gazebo/runtime/ros2/policy_validation/before_native_boundary_fix
```

### 训练尺寸车辆及道路加宽对照

当前默认已切换至矩形车；原 JetAuto 场景可通过 `gui --config jetauto_local_junction.json` 恢复。
两轮均为三车混合路线、原不对称起点、同一 `reward7.38` 权重、S=3/T=15、60 秒预算，保留全部停车保护。

| 车辆 / 单车道 | 实测结果 |
| --- | --- |
| 48×24 cm 矩形车 / 45 cm | 32 帧、约 24 秒后 `car_0` 倒车转偏并越界；三车停稳，无车辆完成路线 |
| 48×24 cm 矩形车 / 67.5 cm | 41 帧、约 31 秒后仍由 `car_0` 倒车转偏触发越界；三车停稳，无车辆完成路线 |

道路加宽后车辆居中时单侧余量由 10.5 cm 增至 21.75 cm；道路外边界、转弯路线、车道中心及出生横向坐标同步更新。
只改变道路，不再缩放车辆或更改训练归一化。此结果不能计为路口通行成功，说明加宽道路仍未消除当前策略的倒车越界行为。
两轮记录分别位于 `policy_validation/vmas_box_three_car/` 和 `policy_validation/vmas_box_wide_road/`，
各自保存生成的地图、配置、world、manifest、测量轨迹、停车状态、实际俯拍图及分析图。
默认模型生成检查与系统测试 44 项（7 项需 Torch/VMAS 而跳过）、推理环境的 15 项策略检查通过。

### 加宽道路后的导航线核对与显示

核对加宽后的实际请求、32 维 Actor 输入和短期目标，模型确实使用新路线：
直行 `car_2` 的目标 Y 为 −0.3375 m，原 45 cm 单车道时为 −0.225 m。
三车出生位置、完整路线和短期目标均使用加宽后的几何；车辆偏向旧线附近不代表仍在读取旧路线。

默认矩形车配置启用 `map.show_policy_references`。每次启动策略，在 Gazebo 中画出
推理器实际重采样并使用的完整参考线：`car_0` 青色、`car_1` 粉色、`car_2` 绿色。
路线直接来自本轮 manifest 的 `reference_paths_world_m`，跟随 `--maneuver` 的实际选择，
不另行猜测或生成一套显示路线。图形没有碰撞体或控制接口，停车后仍保留以便对照。
调试线也会出现在俯拍图中；做视觉车道识别实验前可清除：

```bash
bash deployment/gazebo/launch_jetauto.sh references --clear
# 根据当前策略 manifest 恢复显示
bash deployment/gazebo/launch_jetauto.sh references
```

生成器保存几何摘要，策略核对路线与当前路宽/转弯几何，ROS2 与显示节点核对同一 `geometry_sha256`；
旧窄路参考文件会拒绝启动。新增测试还将 Actor 输入中的参考点反算至世界坐标，核对实际目标点，
避免只检查导出的路线而遗漏观测链路。

10 秒实测完成 14 次推理、到时停稳，无故障；车辆仍有偏离新目标的行为，未声称解决闭环跟踪。
记录在 `policy_validation/reference_audit/`，包含实际俯拍画面、输入与目标点核对数据及 `reference_audit.png`。
系统测试 47 项（9 项需 Torch/VMAS 而跳过）与推理环境 17 项策略测试通过。
