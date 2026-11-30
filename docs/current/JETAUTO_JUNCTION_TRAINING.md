# Gazebo 同款路口的 VMAS / JetAuto 训练场景

场景名为 `CPM_mixed_jetauto`，由现有 `ScenarioRoadTraffic` 与 Actor/NOD 训练入口运行。
地图复用 Gazebo 的纯几何生成器，使用当前局部双车道路口，不加载完整 CPM 外环或合流道路。
原 `CPM_mixed`、全局 `AGENTS` 尺寸和已有权重保持原样。

## 出生、导航和重置

按 CPM_mixed 原来的实现采样，不使用 Gazebo 展示中的固定三车剧本：

1. 每次重置，在 12 条路线中均匀随机选择一条（四个来向，各直行、左转、右转）。
2. 在该路线的 `[6, N//2)` 点索引区间均匀选择出生点，朝向取该点的路线切向。
3. 初速度在 `[0, 1)` 训练单位速度范围内随机采样，方向沿路线。
4. 依次放置三车，要求中心距不小于车辆对角线的 1.2 倍。
5. 单车驶出路线入口或出口后，按原 CPM_mixed 流程仅重新采样该车；训练碰撞沿用整环境重置逻辑。

不要求三车来自不同方向，不给某台车永久指定左转、右转或直行。
随机种子控制采样，可重复实验。局部路线使用约 0.02 m 的均匀训练坐标采样间隔，
保证原来的点索引窗口有效。短期参考点仍为三个，观测仍为每车 32 维。

## 当前默认：原始 CPM 奖励（2026-11-29 恢复）

新训练默认 `cpm_original`，NOD 和 XP-MARL 共用原始 CPM 的奖励公式、系数与裁剪：

| 分项 | 当前原始设置 |
| --- | --- |
| 前进 | 原始未单位化前视向量与位移的加权点积，除以 `策略速度上限 × dt`，系数 0.1 |
| 速度 | 原始参考方向上的投影速度，系数 0.05，反向项惩罚加倍 |
| 时间 | 原始前进正奖励 / 反向负奖励，按速度比例计算，系数 0.05，静止为 0 |
| 到达出口 | 0 |
| 车车接触 / 道路接触 | 各 −1，两个分项可叠加 |
| 近边界 / 近车 | 原始指数距离惩罚，各 −0.2 |
| 路线偏离 / 转向突变 | 原始公式，各 −0.02 |
| 预测风险惩罚 | 关闭 |
| 最终单步裁剪 | [−1, +1] |

奖励速度上限为策略指令上限 1.0，与原 CPM 一致；底盘的 2.5 能力上限只用于动力学。
距离阈值仍使用原来的车宽、车长、路宽计算公式，具体几何取当前 JetAuto 场景。
保留同步 SAT 碰撞检测和重生历史修复；车辆、道路、传感器及三车设置没有回退。
不再使用 V2 的弧长奖励或 V3 的通行预算、出口奖励、固定时间成本和预测风险成本。

```bash
conda activate sigmarl
python scripts/train_jetauto_junction.py --method xp_marl --reward-version cpm_original
```

不传 `--reward-version` 也默认原始奖励。该命令从零启动新训练，不加载 V3 权重。
`baseline_provenance.json`（XP）或 `scene_contract.json`（NOD）记录 `reward_version: cpm_original`。
已有训练进程不会热更新，旧 V2/V3 检查点默认按保存的奖励契约回放，仅作为历史对照保留。
原始公式依赖参考点间距，这一性质也随公式恢复；当前地图、车模和采样间距与原 CPM 不同，
因此恢复公式不意味着奖励数值必须等于旧 CPM 的约 6 分。

## 历史实验奖励：jetauto_reward_v3

以下为保留用于历史回放的 V3 实验，当前默认训练已恢复原始 CPM 奖励。
以单车从本次出生点到出口的一次通行为单位标定：

| 分项 | V3 定义 |
| --- | --- |
| 前进 | `0.5 × Δs / 出生时剩余路线弧长`，整次正向通行累计最多约 +0.5 |
| 安全到达出口 | +0.5；同帧车车或道路接触不得领取 |
| 速度奖励 | 0，避免同一次前进重复计奖 |
| 时间成本 | 每步 −0.002，停车不获奖励，短时让行成本较小 |
| 提前避让 | 预测未来 1.5 s 物理时间的匀速最近接近距离，对接近车体保守包络的相向/交汇车辆施加最多 −0.05/步的风险成本 |
| 车车或道路接触 | −2；同帧不再给正向前进奖励，原有其他几何惩罚仍计入 |
| 最终裁剪 | [−5, +1]，避免把 −2 的碰撞成本裁回 −1 |

路线剩余长度固定于出生点，正反移动的弧长增量相互抵消；重生同步历史，不能用瞬移取得进度。
成功通行的正收益上限约为 +1，扣时间及几何惩罚；一次碰撞成本大于这个完整通行收益。
这不是安全约束或无碰撞保证，也不要求训练分数接近 CPM 的 6 分。
风险预测使用当前世界速度和车体外接圆（另加 3 cm 物理余量），作为奖励塑形信号；
静止、同速或远离的车辆对不产生此风险惩罚，实际接触标记仍只由真实矩形 SAT 判断。

`scene_contract.json`（NOD）或 `baseline_provenance.json`（XP）记录版本和具体系数。
旧权重默认按其侧车文件里保存的完整目标系数评估，V2/V3 分数不能混用。
V3 调试阶段的无预测成本试训也保留其原始契约，正式对照时检查 `reward_contract` 和源码摘要。
可用训练入口的 `--reward-version jetauto_reward_v2` 显式运行旧目标对照；已有进程不会热更新为 V3。

## 历史奖励修正：jetauto_reward_v2

以下为保留用于对照的 V2 修正，仅对 `CPM_mixed_jetauto` 生效：

- 单车重生只同步该车最新奖励历史的位置、速度及路线编号，保留其他车辆和环境的历史；
  重生后静止不会产生前进奖励。XP-MARL 适配器也保留原版单车重置时会清空的历史。
- 前进、速度和时间项按策略速度指令上限 `1.0` 归一化，底盘能力上限 `2.5` 仅用于动力学。
- 前进奖励使用车辆前后两帧在路线上的投影弧长差 `Δs / (v_command_max × dt)`；
  速度项使用路线单位切向上的有符号速度。对同一折线加密采样不会改变奖励，倒行对应负奖励。
- 路线误差、近距离、转向变化及碰撞惩罚和原有系数保持不变，所有分项合计后仍裁剪至 `[-1, 1]`。

新 NOD 训练的 `scene_contract.json`、XP-MARL 的 `baseline_provenance.json` 记录奖励版本。
旧训练目录与权重不改写；更早结果使用 `legacy_v1`，不能与新版本直接比较奖励分数。
仅更新奖励代码不会改变旧 Actor 的行为。

### 同步车体碰撞检测

当前另记录 `vehicle_collision_version: synchronous_sat_v1`。原来的 `c2c` 分支依次刷新
车体顶点，并立即与后面车辆尚未刷新的顶点比较，导致车车碰撞判断混用两帧轮廓。
JetAuto 环境现在统一从同一时刻的全部车辆位姿计算旋转矩形 SAT 接触（含相切、重叠），
同时用于奖励、重置及碰撞日志；车辆尺寸和控制动作不变。NOD 与隔离 XP-MARL 共用此修正，
固定的官方源码不改写。

先前仅标记 `jetauto_reward_v2`、没有此碰撞版本的训练仍使用旧检测。
修正检测不会让旧 Actor 自动学会避让，需要新建训练轮次。奖励最高不等于安全性最高：
应同时比较固定评估场景中的车车接触、道路接触及出口通行量。

道路碰撞检查使用路面外轮廓，保留 2.5 cm 的物理路缘容差。
仅将碰撞多边形的引道端点向外延长一个车长，避免把原有入口/出口重置误判为整环境道路碰撞；
道路侧缘和弯道保持实际几何与容差。参考路线的入口/出口坐标不向外移动。

## JetAuto 参数与动力学

专用 Gazebo 配置为 `deployment/gazebo/config/jetauto_training_junction.json`，
继承当前 67.5 cm 单车道路口，车辆改用 JetAuto 的真实外廓。
空间比例 S=3，时间比例 T=15；训练步长 0.05 s 对应 0.75 s 物理时间。

| 参数 | Gazebo / 物理单位 | 训练单位 |
| --- | --- | --- |
| 车长×车宽 | 0.302×0.26 m | 0.100667×0.086667 m |
| 单车道宽 | 0.675 m | 0.225 m |
| 策略平移速度上限 | 0.20 m/s | 1.0 m/s |
| 底盘 X / Y 速度上限 | 0.40 / 0.30 m/s | 2.0 / 1.5 m/s |
| 底盘角速度上限 | 1.2 rad/s | 18 rad/s |
| 平移加速度上限 | 0.4 m/s² | 30 m/s² |
| 角加速度上限 | 2 rad/s² | 450 rad/s² |

Actor 仍输出 `[v, δ]`。使用现有 Gazebo 桥接的虚拟自行车映射（模型坐标 `l_f=l_r=0.08 m`），
并不将这个虚拟轴距解释为 JetAuto 的机械轴距。
先计算 RK4 与原训练阻尼产生的世界速度目标，再使用底盘加速度限制追踪；世界速度目标在一个策略间隔内保持。
执行器以 15 个子步近似积分（每步 0.05 s 物理时间），将位移平均速度交给 World 积分，
随后恢复末端速度用于下一帧观测。车辆关闭额外 World 阻尼，避免重复施加 0.25 的目标映射阻尼。

这是现有 Gazebo 平面执行器的训练近似，不包含麦克纳姆滚子、轮胎打滑、相机误差或通信延迟。
不能由这一近似直接认定实车运动已经匹配。

## 训练

使用主机 `sigmarl` 环境，不需要启动 Gazebo 或 ROS2。

### 当前建议：先验证确定性通行能力

`20261129_211320/01_joint` 的第 115 批快照显示，安全优势在第 21 批启用后造成强任务屏蔽和 KL 停止。
第 23 批保存的最佳权重，确定性回放停车比例约 87%，不能据训练碰撞下降认为学会了安全通行。
因此先运行独立通行对照，不接着执行旧第二阶段。

新配置 `00_navigation.json` 与原 `01_joint.json` 相比，仅关闭 Actor 的安全约束反馈及意见调节 α，
并更换输出目录。保持原始奖励、地图、三车、动力学、NOD 监督和数值保护，NOD、Safety Value 继续独立学习。
Safety Value 仍使用 DGPPO 目标训练；`is_using_safety_constraint=false` 保证超过原 20 批预热也不会改写 Actor 优势。
导航阶段默认 250 批，每批 4096 团队帧，不要求先跑完整轮次才能评估。

```bash
cd ~/Projects/sigmarl-nod-TSC
conda activate sigmarl
export WANDB_MODE=offline
export JETAUTO_NAV_RUN="outputs/current/jetauto_junction/nod_navigation/$(date +%Y%m%d_%H%M%S)"

python scripts/train_jetauto_staged.py --run-dir "$JETAUTO_NAV_RUN" --stage navigation
```

先在约第 30～50 批保存检查点后，用另一个终端冻结权重评估：

```bash
conda activate sigmarl
# 替换为上面实际生成的目录，不要在这里重新生成时间戳。
export JETAUTO_NAV_RUN="outputs/current/jetauto_junction/nod_navigation/<本次时间>"
python scripts/evaluate_jetauto_nod.py \
  --model-path "$JETAUTO_NAV_RUN/00_navigation" --num-envs 16 --steps 512 --seed 101
```

默认使用确定性 Actor，结果保存在本次模型的 `evaluation/<时间>/safety_summary.json`，
含安全出口通行量、停车比例、均速、路线偏差、车车与道路接触及奖励分项。
评估独立运行，不修改或中断训练。`--stochastic-actions` 用于探索动作对照，不能替代确定性通行评价；
训练完整结束后，可加 `--final-checkpoint` 比较最终权重。

先检查确定性通行量能否持续提升、停车和路线偏差能否下降，再判断后续安全微调。
不要仅按奖励正负、训练是否满 250 批或碰撞频率下降决定切换。
`navigation` 完成不会生成旧 `joint` 的完成标记，不能自动进入旧 `control` 阶段。

### 保留对照：Gazebo 对应场景的 NOD 两阶段联合训练

2026-11-29 已提供 `configs/current/jetauto_error_scale/01_joint.json`、`02_control.json`：
沿用 `error_scale_scratch` 的从零两阶段方法，将场景替换为 `CPM_mixed_jetauto`、三台 JetAuto。
它不依赖历史 `reward7.21`，也不加载原四车检查点；训练策略需要在新场景重新学习。

| 阶段 | 批数 | 更新内容 | 学习率 |
| --- | ---: | --- | --- |
| joint / 01_joint | 250 | Actor、消息网络、任务 Critic、监督 NOD、独立 Safety Value | Actor/消息 2e−4，NOD 1e−3 |
| control / 02_control | 70 | NOD 全程冻结；前 20 批 Value 预热，后 50 批控制器和 Value 微调 | Actor/消息 5e−5，KL 阈值 0.01 |

两阶段均采用原始 CPM 奖励 `cpm_original`、seed 5080868027432654403、32 并行环境、
4096 团队帧/批、128 步、minibatch 512、最多 60 个 PPO epochs。
NOD 阶段一每批监督更新，阶段二参数冻结但意见在线演化；使用原 gated DGPPO 安全优势。

数值保护（2026-11-29）：两阶段的高斯位置参数采用 `3*tanh(loc/3)` 限制，
标准差范围为 `[0.05, 1]`，防止 Tanh 动作分布严重饱和后概率比溢出。
阶段一也启用 `ppo_target_kl=0.01`，不再只在第二阶段启用 KL 停止；
每次损失计算前检查概率比和 KL，超过阈值结束当前批次的后续 PPO 更新，重新采样。
优势、奖励和实际 PPO 比率公式不作截断替换。梯度非有限时在优化器更新前报错。
历史检查点缺失这些字段时保留旧分布设置；新模型的元数据、场景契约记录新设置，
VMAS 回放和 Gazebo 桥接通过同一 Actor 工厂加载这些字段。

若旧运行在约第 22 批报 `combined_loss.isinf()`：这是启用安全优势后策略饱和导致的数值问题，
应使用修复后的配置和新的实验目录重训；原运行权重保留作诊断，不直接当作已完成的第一阶段。
启动器检查两阶段 `policy_numerics` 一致；第一阶段未完成时禁止开始第二阶段。
非有限损失会在输出目录的 `numerical_failure/` 保存具体损失、概率比、优势及复现张量。

```bash
cd ~/Projects/sigmarl-nod-TSC
conda activate sigmarl
export WANDB_MODE=offline

# 设置一次实验目录；第二阶段使用同一个值。
export JETAUTO_RUN="outputs/current/jetauto_junction/nod_two_stage/$(date +%Y%m%d_%H%M%S)"

# 第一阶段，正常结束后再执行下一条。
python scripts/train_jetauto_staged.py --run-dir "$JETAUTO_RUN" --stage joint

# 第二阶段，自动读取本次 01_joint/final 的四组网络。
python scripts/train_jetauto_staged.py --run-dir "$JETAUTO_RUN" --stage control

# VMAS 中查看训练后的三车场景。
python main_testing.py --method nod --scenario CPM_mixed_jetauto \
  --model-path "$JETAUTO_RUN/02_control" --max-steps 1200 --no-speed-print
```

新终端请将 `JETAUTO_RUN` 设置为第一阶段实际输出的实验目录，不要再次生成时间戳。
启动器会检查阶段完成标记、四组权重、奖励、车辆尺寸、S/T 和地图摘要；输出已有权重时拒绝覆盖。
训练目录含 `scene_contract.json`、有效 `launch_config.json` 和成功完成后的 `stage_complete.json`。
可以在全新目录给两条训练命令都加 `--smoke`，验证两批次交接；正式第二阶段不能加载 smoke 第一阶段。
短训只验证流程，不能证明收敛或安全性。

训练结束后，在 Gazebo 验证：

```bash
bash deployment/gazebo/launch_jetauto.sh gui --config jetauto_training_junction.json

# 另一终端，先设置为同一个 JETAUTO_RUN，再执行：
bash deployment/gazebo/launch_jetauto.sh policy \
  --model-path "$JETAUTO_RUN/02_control" --duration 30
```

若已有其他 profile 的 Gazebo 容器在运行，先结束该场景，再加载 JetAuto 训练 profile。
VMAS 训练模型复用了 Gazebo 路面几何和桥接平面执行器参数，Gazebo 中仍需验证实际物理与时序差异。

### 原有单阶段入口

单阶段 Actor/NOD 联合训练入口继续保留，默认 seed 101、250 批，无第二阶段自动交接。

```bash
conda activate sigmarl

# 有限验证：两个批次、128 个团队帧；不用于评价策略通行能力
python scripts/train_jetauto_junction.py --smoke

# 正式训练：250 批次，每批 4096 个团队帧，三车并行观测
python scripts/train_jetauto_junction.py

# 等价基础入口；专用启动器额外记录场景参数与独立运行目录
python main_training.py --config configs/current/config_jetauto_junction_scratch.json
```

专用启动器默认使用 CPU、4 个 Torch 线程，支持 `--seed`、`--threads`、`--output` 和 `--config`。
正式运行输出到 `outputs/current/jetauto_junction/scratch/<时间>/`，默认 W&B 离线记录。
目录包含权重、训练曲线、数据 JSON 和 `scene_contract.json`（完整场景、物理参数、几何摘要及采样约定）。
不覆盖已有权重目录；若要调整训练步数或设备，修改这份独立配置。

## XP-MARL 同场景训练

已增加原版 XP-MARL 的同场景环境适配器。策略、PriorityModule、学习型优先级排序、
顺序动作传播、Critic 和 PPO 使用隔离的官方 1.2.0 实现，官方文件仍通过原 SHA256 校验。
场景适配器提供当前 JetAuto 几何、平面执行器、路面碰撞、CPM_mixed 出生/重置及上述共享奖励修正。
该进程不加载 NOD、Safety Value 或 DGPPO，也不修改原始 CPM 基线训练入口的默认环境。

```bash
conda activate sigmarl

# 两批次有限验证
python scripts/train_jetauto_junction.py --method xp_marl --smoke

# 正式训练：250 批次 × 4096 团队帧
python scripts/train_jetauto_junction.py --method xp_marl
```

配置为 `configs/current/config_jetauto_junction_xp_marl.json`，正式权重输出到
`outputs/current/jetauto_junction/xp_marl/<时间>/`；短训输出到 `xp_marl_smoke/<时间>/`。
保存 Actor/Critic 及 `priority_policy`、`priority_critic` 四组权重；
`baseline_provenance.json` 记录原版源码、环境适配器、解析后的物理配置及版本摘要。
训练种子沿用原版固定值 0；`--seed` 暂仅用于 NOD 启动器。

早期方法试跑使用 `legacy_v1`，随后为 V2/V3；2026-11-29 起新训练默认恢复 `cpm_original`。
比较两种算法时必须使用同一奖励版本；不能由单个不同种子的运行判断算法优劣。

已完成两个批次的实际训练和原版优先级权重保存，并验证训练后重新加载、确定性动作传播与场景回放。

### 从现有跟路策略初始化

已有 V2 策略具备跟路能力时，可以保留 Actor 和优先级 Actor，重新初始化两个 Critic 和优化器，
在新目标下训练。不能把旧目标的价值估计和最佳奖励直接当作 V3 的初始评价。
此方式属于 JetAuto 专用微调实验，原版 CPM 从零训练入口保持原样。

```bash
python scripts/train_jetauto_junction.py --method xp_marl \
  --reward-version cpm_original \
  --init-model-path outputs/current/jetauto_junction/xp_marl/20261127_175346
```

默认采用 `config_jetauto_junction_xp_marl_finetune.json`：150 批，Actor/Critic 学习率 5e−5，
每批 30 次优化；输出到 `xp_marl_finetune/<时间>/`。
来源权重、SHA256 和重置方式记录在 `baseline_provenance.json`，原件保留在 `initialization/`。
加载过程使用的负分文件名只是低于任何实际回报的初始化标记，首次保存实际检查点后删除，
不代表测得奖励。默认不传 `--init-model-path` 仍为从零训练。

### 安全和通行评估

训练目录新增 `training_safety_metrics.jsonl`，记录奖励分项、车车接触频率、道路接触和安全出口通行量。
指标按主训练环境的实际步进窗口统计，包含最初环境规格检查的步进；不混入 NOD 的独立 Safety Value 采样。
这些接触频率是逐车/逐步指标，不是回合失败概率。

```bash
python scripts/evaluate_jetauto_xp_marl.py \
  --model-path outputs/current/jetauto_junction/xp_marl_finetune/<时间> \
  --num-envs 16 --steps 512 --seed 101
```

评估会先冻结完整检查点，保存 `safety_summary.json`：车车接触、道路接触、安全出口通行量、
速度、低于 0.02 m/s 的停车比例、同一车辆生命周期内最长停车步数及奖励分解。
同时检查通行量和停车，不能把全停车误判成避让成功。
`--reward-version jetauto_reward_v3` 可对 V2 冻结权重做同轨迹奖励审计；不修改权重或控制动作。
评估和 `main_testing.py` 都支持 `--final-checkpoint`，可显式比较最终权重与默认的训练奖励最佳权重。
应按通行量、接触和停车指标选取候选，不能仅依据文件名中的奖励。

### XP-MARL 可视化

必须用原版 Actor、学习型优先级和顺序动作传播一起推理。此前用默认 `--method nod`
加载 XP 权重，会进入当前 NOD 的权重迁移逻辑，不能当作 XP-MARL 的效果。
当前 `main_testing.py` 支持显式 `--method xp_marl`，并自动识别原版 XP 元数据，
转交隔离的原版进程。结果写入带 `xp_marl_` 前缀的新目录，保留之前的回放记录。

```bash
python main_testing.py --method xp_marl --scenario CPM_mixed_jetauto \
  --model-path outputs/current/jetauto_junction/xp_marl/20261127_160526 \
  --max-steps 1200 --no-video --no-speed-print
```

此 XP 入口的 `--no-video` 仍显示实时窗口；省略此选项时通过 ffmpeg 流式导出 MP4，
不依赖当前 conda 环境缺少的 OpenCV，也不把整段 RGB 帧保存在内存中。
`test_setup.json` 与 `evaluation_provenance.json` 记录实际推理后端，后者也记录当前碰撞版本。

## NOD 新权重的 Gazebo 验证

新场景权重需要使用匹配的 JetAuto 部署场景，而不是 48×24 cm 的矩形对照车。
桥接会保留新场景的归一化和参考点采样规则，并校验车辆尺寸、路宽与 S/T，避免再次输入旧场景观测。

```bash
bash deployment/gazebo/launch_jetauto.sh stop
bash deployment/gazebo/launch_jetauto.sh gui --config jetauto_training_junction.json

# 另一终端，用正式训练的输出目录替换下列路径
bash deployment/gazebo/launch_jetauto.sh policy \
  --model-path outputs/current/jetauto_junction/scratch/<时间> --duration 60
```

训练采用 CPM_mixed 随机采样；当前 Gazebo 验证仍默认采用已配置的固定三车混合路线，
用于重复对照。训练的出口重置用于持续采样，Gazebo 的有界策略运行到短引道目标后停车。

## 已完成的验证

2026-11-27：

- 地图、三车几何、随机路线/出生窗口、初速度、车距、单车重置与出口处理验证通过。
- 验证启动加速和倒车过渡的解析位移与末端速度，避免用平均速度充当下一帧反馈。
- 连续环境步进、道路碰撞回归、DGPPO/NOD 基础检查共 27 项通过。
- Gazebo 离线检查 47 项（9 项需 Torch/VMAS 而跳过）与原检查点策略检查 17 项通过。
- 实际执行两个训练批次，Actor、NOD、Safety Value 均有优化更新，并保存、重新加载了检查点。
- 新检查点通过外部状态推理器加载，维度为 `1×3×32`，车辆外廓为 `0.100667×0.086667` 训练米。

短训目录为 `outputs/current/jetauto_junction/smoke/20261127_122328/`，
其中 `spawn_route_preview.png` 展示三个随机重置样本，`spawn_route_preview.json` 保存真实采样值。
上述早期测试验证环境与训练流程能够运行，不作为 V3 策略收敛的证明。

### 本轮 V3 优化验证（2026-11-27）

完成 76 项相关回归测试，NOD 两批短训、XP-MARL 从零及 Actor 初始化训练、两个 Critic 重置、
旧目标回放、奖励重构及最终权重加载均通过。固定状态标定得到：安全通行约 +0.976、等待一步 −0.002、
碰撞步约 −2.002（未计额外几何惩罚）。

从零的 24 批短训出现停车倾向，因此本轮候选保留已有跟路 Actor，先做 16 批通行目标微调，
再做 16 批含前瞻风险的微调，每阶段重置对应目标的 Critic。每批 4096 团队帧、30 次优化。
这属于有限试训，不能据此判断完整训练的最终性能。

两个种子 101、202，各 16 个环境、各 511 步的确定性测试：

| 指标（两组汇总） | 初始化前 | 最终候选 |
| --- | --- | --- |
| 车车接触的环境时间步 | 217 | 193 |
| 安全出口通行量 | 1434 | 1465 |
| 道路接触样本 | 0 | 0 |
| 速度低于 0.02 m/s 的车辆样本比例 | 0% | 0% |

有小幅改善，仍有碰撞，不能视为无碰撞策略。候选选择使用了这些评估种子，不属于独立留出集验证。
报告及图表：`outputs/current/jetauto_junction/optimization_v3/optimization_report.json`、
`optimization_validation.png`。其中同时保留从零、无预测成本、训练奖励最佳及最终权重的完整对照。

```bash
python main_testing.py --method xp_marl --scenario CPM_mixed_jetauto \
  --model-path outputs/current/jetauto_junction/optimization_v3/predictive_pilot_xp \
  --final-checkpoint --max-steps 1200 --no-video --no-speed-print
```
