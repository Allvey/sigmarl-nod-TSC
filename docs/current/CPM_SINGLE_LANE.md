# CPM 尺寸的单车道路口

场景名：`CPM_mixed_single_lane`。每方向一条、双向共两条车道；只有中央十字路口及其四条进出口，不含外围路网。训练使用原始 CPM 车辆和动力学，Gazebo 使用同一份几何的等比例副本。

| 项目 | VMAS 训练 | Gazebo 默认部署 |
|---|---:|---:|
| 车辆长 × 宽 | 0.16 × 0.08 m | 0.48 × 0.24 m |
| 单条车道宽 | 0.18 m | 0.54 m |
| 双向道路总宽 | 0.36 m | 1.08 m |
| 路口活动范围 | 3 × 3 m | 9 × 9 m |
| 场地含边缘 | 3.6 × 3.6 m | 10.8 × 10.8 m |
| Actor 速度指令上限 | 1 m/s | 0.2 m/s |
| 策略决策间隔 | 0.05 s | 0.75 s |

原始 CPM 每条车道约 0.15 m，这里加宽 20%。车辆尺寸、虚拟前后轴距各 0.08 m、最大转角 35°、RK4 和 VMAS World `drag=0.25` 沿用 CPM。参考点间距约 0.08–0.0863 m，避免旧 JetAuto 场景的 0.02 m 密集采样进一步改变原始前进奖励的尺度。

三车按 CPM_mixed 的方法随机选择 12 条路线之一（四入口 × 直行/左转/右转），在参考点索引 `[6, N//2)` 内随机出生，采用原有随机初速度和至少 `1.2 × 车体对角线` 的出生间距，驶出后重新采样。Gazebo 默认给出一组不对称的固定出生点及直行、左转、右转各一条路线，以便观察单次部署；它尚不实现训练时的随机重生循环。

奖励采用 `cpm_original`，保留原始公式、系数和 `[-1,1]` 单步裁剪，以及已经修复的重生历史同步、同步车辆碰撞检测。该场景拒绝 V2/V3 奖励。新训练配置使用 NOD Actor/在线意见；NOD 与 Safety Value 独立学习，暂不将 DGPPO 安全优势反馈给 PPO，与前一轮 navigation 配置保持一致。

## 启动训练

在项目根目录执行。训练发生在 VMAS，无须启动 Gazebo。训练从头开始，输出自动创建时间戳目录，旧权重不覆盖。

```bash
conda activate sigmarl
export WANDB_MODE=offline
python scripts/train_cpm_single_lane.py
```

默认 250 批、每批 4096 帧、32 个并行环境、每回合 128 步；完整配置位于 `configs/current/config_cpm_single_lane.json`。这是新地图，需要重新训练；历史四车道 CPM 或 JetAuto 权重不等同于该场景训练结果。

只检查训练接线：

```bash
python scripts/train_cpm_single_lane.py --smoke
```

短检查仅 2 批 / 128 团队帧，不能用于评价收敛或当成可用权重部署。

用新运行目录替换下方路径，评估确定性动作的通行、碰撞、停车和路线偏差：

```bash
python scripts/evaluate_jetauto_nod.py \
  --model-path outputs/current/cpm_single_lane/scratch/你的运行时间戳 \
  --num-envs 16 --steps 512 --seed 101
```

## Gazebo 部署

原生尺寸定义在 `deployment/gazebo/config/cpm_single_lane_native.json`；部署文件 `cpm_single_lane_scaled.json` 只声明空间 3 倍、时间 15 倍。加载器统一换算道路、所有转弯段、标线、出生点、车体及速度等参数。训练解析器再除以空间比例，双方共用同一份几何。修改车道或转弯形状后需要重新生成场景并重新训练，桥接会拒绝与训练地图不一致的部署。

```bash
bash deployment/gazebo/launch_jetauto.sh gui --config cpm_single_lane_scaled.json
```

如已有其他配置的 Gazebo 容器，先结束旧场景再启动；启动器会检查配置是否一致。另一个终端执行：

```bash
bash deployment/gazebo/launch_jetauto.sh policy \
  --model-path outputs/current/cpm_single_lane/scratch/你的运行时间戳 \
  --duration 60
```

桥接输入先用 Gazebo 真值；距离、速度和角速度映射回原生训练单位，参考线和边界使用训练时相同的采样。Actor 原始动作保留给下一步观测；RK4/World 阻尼在控制映射阶段复现一次，Gazebo 方块车直接保持世界坐标速度，避免再叠加 JetAuto 加速度模型。ROS2 指令使用专用 `controller/world_cmd_vel` 话题；其他旧配置仍按原来的车体坐标速度和加速度限制执行。

空间比例 `S=3`、时间比例 `T=15`：

- 定位输入：`p_model = p_gazebo / S`，航向角不变。
- 速度输入：先转到世界坐标，再 `v_model = v_gazebo × T/S`；`yaw_rate_model = yaw_rate_gazebo × T`。
- 执行速度：由原始动力学得到下一步世界速度后，`v_gazebo = v_model × S/T`、`yaw_rate_gazebo = yaw_rate_model/T`。
- 物理决策间隔：`dt_gazebo = dt_model × T`。空间放大并不自动代表必须放慢时间；这里显式放慢，以保持部署速度为 0.2 m/s。

Gazebo 仍有消息延迟、物理引擎离散误差、碰撞接触和提前停车保护，因此几何与无碰撞动力学对齐不代表完整闭环轨迹必然一致。当前比例由训练场景约定，桥接会拒绝随意更改 `--space-scale` / `--speed-limit`。真正 JetAuto 长宽比不同，不能用单一比例同时得到其车长和车宽；本方案先用等比例方块车验证。

## 预览与检查

```bash
python scripts/preview_cpm_single_lane.py
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=/tmp/sigmarl-pytest-deps \
  python -m pytest tests/test_cpm_single_lane.py -q
```

预览位于 `outputs/current/cpm_single_lane/preview/scene_preview.png`。测试覆盖整个道路与出生点的几何相似性、三种转向的车体通行空间、CPM 随机出生、原生 VMAS 积分与桥接速度对照，以及实际短训练、评估和冻结策略推理。pytest 依赖目录是本机验证用的辅助目录；也可在安装了 pytest 的兼容训练环境执行。
