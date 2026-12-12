# CBF 基础训练与 NOD / 策略轨迹 Safety Value 接续训练

## v19 固定 α 硬门控三阶段复现

这条路线从随机初始化开始，以原 `21_v19_actor_gated` 为对照。三个阶段统一使用 4 车 `CPM_mixed`、CBF 奖励和训练种子 `5080868027432654403`。

| 阶段 | 轮次 | 训练内容 |
| --- | ---: | --- |
| `01_cbf_ppo` | 250 | 使用 `2a8b05d`（加入CBF奖励）的纯 CBF-PPO 配置从头训练 Actor 和任务 Critic。 |
| `02_nod_pair_value` | 500 | 自动选择阶段 1 奖励最高的中间检查点。将 Actor 的新增意见输入列初始化为零，并固定 Actor、任务 Critic 和意见消息模块。前 30 轮同时监督训练 NOD 和 Safety Value，之后固定 NOD，继续拟合 Safety Value。 |
| `03_actor_gated` | 60 | 固定 NOD 和 Safety Value，用 PPO 微调 Actor、意见消息和任务 Critic。沿用车车硬门控、固定 `α=10`、安全惩罚权重 `0.05` 和 KL 阈值 `0.005`。 |

NOD 使用几何证据和未来责任标签监督误差方差与意见。Safety Value 使用独立的确定性策略采样，按 v19 的事件采样规则拟合未来 10 步的三圆净距峰值风险，学习率固定为 `3e-4`，输入不包含意见。第三阶段从第二阶段的 `final` 加载三个模块。

在项目根目录依次执行这三条命令。

```bash
config_dir=configs/current/v19_cbf_three_stage
python main_training.py --method ppo --config "$config_dir/01_cbf_ppo.json" &&
python main_training.py --method nod --config "$config_dir/02_nod_pair_value.json" &&
python main_training.py --method nod --config "$config_dir/03_actor_gated.json"
```

检查点和日志统一写入 `checkpoints/nod_v19_cbf_three_stage/seed5080868027432654403/`，最终控制器在 `03_actor_gated/final`。先前联合训练版的配置和结果仍位于各自的 `v19_three_stage` 和 `nod_v19_three_stage` 目录。

每轮指标追加到各阶段的 `training_metrics.jsonl`。第一、三阶段在奖励创新高时保存 `reward*_policy.pth` 等权重，训练结束时输出 `reward*_training_process.pdf`。W&B 沿用当前环境设定，需要纯本地记录时可显式设置 `WANDB_MODE=offline`。

原 v19 在开始拟合车车 Value 时重新初始化 Value 权重，并继承 `03_control_critical/final` 的采样策略与关键起点缓冲。此处使用固定的 CBF-PPO 策略采样，并在阶段 2 重新积累关键起点，因此训练数据分布会有差别。原 v19 在 500 和 1000 轮前各 100 轮的训练轨迹上，按预警样本数汇总的召回率分别为 61.32% 和 62.10%，峰值净距 MAE 的逐轮均值分别为 4.46 和 3.85 cm。历史 `reward3.28` 来自原流程，三阶段版的控制效果以配对评估为准。

```bash
old_run=checkpoints/nod_policy_rollout_safety_legacy_4cars/seed5080868027432654403
new_run=checkpoints/nod_v19_cbf_three_stage/seed5080868027432654403
python utilities/evaluation_tase26.py \
  --model-paths "$old_run/21_v19_actor_gated" "$new_run/03_actor_gated" \
  --legends "v19 Original" "v19 Three Stage" --checkpoint-kind final \
  --scenarios CPM_mixed intersection_3 --seed 101 --num-simulations 32 --steps 1200 \
  --output-root outputs/benchmarks/v19_cbf_three_stage
```

### 第三阶段对照：意见调节车车 α

从同一份 `02_nod_pair_value/final` 开始训练 60 轮。启用 `dgppo_opinion_alpha`，将意见方差上限设为 `1.0`，以适应该 NOD 的方差量级。满足车辆对身份、交互、安全侧、方差和 TTC 筛选，且 `|z| > 0.1` 时，使用 `α = 10 + 2z`，其余情况使用基础值 `10`。NOD 与 Safety Value 冻结，其他 PPO 和硬门控设置沿用固定 α 分支。

```bash
python main_training.py --method nod \
  --config configs/current/v19_cbf_three_stage/03_actor_gated_opinion_alpha.json
```

输出在同一训练根目录下的 `03_actor_gated_opinion_alpha/`。可用其中的 `training_metrics.jsonl` 查看 `safety_value/opinion_applied_count` 和 `safety_value/opinion_agent_flip_rate`，分别确认意见的作用范围和硬门控判定的改变频率。

若要观察延长训练的效果，可从自适应分支第 60 轮的 `final` 接训 30 轮。PPO 主参数组和消息参数组分别沿用此前训练结束时的学习率 `1e-6`、`3e-6`，在这 30 轮内保持固定。接训加载模型权重并重新初始化 PPO Adam 和采样进程。输出目录为 `03_actor_gated_opinion_alpha_continue30/`，该目录日志的第 1 轮对应累计第 61 轮。

```bash
python main_training.py --method nod \
  --config configs/current/v19_cbf_three_stage/03_actor_gated_opinion_alpha_continue30.json
```

### 第三阶段长训：从第二阶段起点微调 500 或 1000 轮

直接加载 `02_nod_pair_value/final`，用意见调节的车车硬门控进行 500 轮 PPO 微调。NOD 和 Safety Value 冻结。主学习率在整个阶段内由 `1e-5` 线性降到 `1e-6`，意见消息模块由 `3e-5` 降到 `3e-6`。日志和检查点写入 `03_actor_gated_opinion_alpha_500/`。

```bash
python main_training.py --method nod \
  --config configs/current/v19_cbf_three_stage/03_actor_gated_opinion_alpha_500.json
```

1000 轮分支同样加载 `02_nod_pair_value/final`。学习率在整个 1000 轮微调阶段内线性衰减，日志和检查点写入 `03_actor_gated_opinion_alpha_1000/`。

```bash
python main_training.py --method nod \
  --config configs/current/v19_cbf_three_stage/03_actor_gated_opinion_alpha_1000.json
```

## 历史配置：10 步车车风险峰值，接续到累计 1000 轮

从第 500 轮的 `final` 检查点再训练 500 轮，恢复 Safety Value 权重、Adam 状态、采样 RNG 和关键起点缓冲。学习率继续使用 `3e-4`。接续日志的第 1 轮对应累计第 501 轮。

```bash
WANDB_MODE=offline python main_training.py --method nod \
  --config configs/current/policy_rollout_safety/19_pair_peak_10step_1000.json
```

```bash
run_root=checkpoints/nod_policy_rollout_safety_legacy_4cars/seed5080868027432654403
python -m scripts.monitor_safety_value "$run_root/19_pair_peak_10step_1000/"

python -m scripts.evaluate_cbf_safety_value_refit \
  --config configs/current/policy_rollout_safety/19_pair_peak_10step_1000.json \
  --before "$run_root/19_pair_peak_10step_500/final_safety_value.pth" \
  --seeds 101 202 303 --alarm-rate 0.01 \
  --output "$run_root/19_pair_peak_10step_1000/compare_to_500.json"
```

## 对照配置：10 步车车风险峰值，接续到累计 500 轮

从第 200 轮的 `final` 检查点再训练 300 轮，恢复 Safety Value 权重、Adam 状态、采样 RNG 和关键起点缓冲。Value 学习率继续使用 `3e-4`。接续输出放在 `19_pair_peak_10step_500/`，接续日志的第 1 轮对应累计第 201 轮。

```bash
WANDB_MODE=offline python main_training.py --method nod \
  --config configs/current/policy_rollout_safety/19_pair_peak_10step_500.json
```

```bash
run_root=checkpoints/nod_policy_rollout_safety_legacy_4cars/seed5080868027432654403
python -m scripts.monitor_safety_value "$run_root/19_pair_peak_10step_500/"

python -m scripts.evaluate_cbf_safety_value_refit \
  --config configs/current/policy_rollout_safety/19_pair_peak_10step_500.json \
  --before "$run_root/19_pair_peak_10step_200/final_safety_value.pth" \
  --seeds 101 202 303 --alarm-rate 0.01 \
  --output "$run_root/19_pair_peak_10step_500/compare_to_200.json"
```

## 对照配置：10 步车车风险峰值与事件采样，200 轮

第 19 版沿用第 18 版的冻结 Actor、NOD、Value 网络和 MSE。标签取同一车辆对未来 10 步（0.5 秒）的有符号风险最大值。
同一次交互的重置前最后一帧参与峰值计算。提前截断的窗口保留已观测到的正峰值，其余截断窗口跳过。

每轮拟合以 **37.5% 预警正样本、37.5% 同一冲突的配对负样本、25% 独立安全负样本** 为目标。
每次冲突最多取最早的 5 个预警起点，配对负样本在第一个预警起点之前 5 帧内寻找，未来 10 步必须完整且无越界。
独立安全样本从记录中始终未越界的同车对轨迹取样，覆盖近距会车和常规安全行驶。
缺少配对负样本时保留已有预警正样本，全轮没有预警正样本时跳过拟合。实际采样比例和截断正样本数写入 `training_metrics.jsonl`。

```bash
WANDB_MODE=offline python main_training.py --method nod \
  --config configs/current/policy_rollout_safety/19_pair_peak_10step_200.json
```

```bash
run_root=checkpoints/nod_policy_rollout_safety_legacy_4cars/seed5080868027432654403
python -m scripts.monitor_safety_value "$run_root/19_pair_peak_10step_200/"

python -m scripts.evaluate_cbf_safety_value_refit \
  --config configs/current/policy_rollout_safety/19_pair_peak_10step_200.json \
  --before "$run_root/18_pair_first_entry_10step_200/final_safety_value.pth" \
  --seeds 101 202 303 --alarm-rate 0.01 \
  --output "$run_root/19_pair_peak_10step_200/matched_recall.json"
```

## 对照配置：SigmaRL 风格观测的车车 Value，200 轮

第 14 版复用 SigmaRL 1.2.0 风格归一化观测。本车 10 维由纵向车速、三个局部导航点、
到参考线距离和到左右边界距离组成。每条邻车边 11 维由四个局部车身角点、二维速度和车车中心距组成。
Value 按可见性掩码和车辆身份组织邻车。Attention 汇总邻车，GRU 累积本车的交互历史，
预测头分别输出各车辆对的风险。短时运动派生量、地图候选摘要、NOD 与 Actor 意图从 Value 直接输入中移出。

沿用第 13 版的冻结 Actor 和 NOD、采样初始状态、种子和 200 轮训练设置。
标签仍为 1 秒真实轨迹的多圆风险峰值，截断窗口中的已见正风险继续作为下界。

```bash
WANDB_MODE=offline python main_training.py --method nod \
  --config configs/current/policy_rollout_safety/14_pair_window_1s_sigmarl_obs_200.json
```

```bash
run_root=checkpoints/nod_policy_rollout_safety_legacy_4cars/seed5080868027432654403
python -m scripts.monitor_safety_value "$run_root/14_pair_window_1s_sigmarl_obs_200/"

python -m scripts.evaluate_cbf_safety_value_refit \
  --config configs/current/policy_rollout_safety/14_pair_window_1s_sigmarl_obs_200.json \
  --before "$run_root/13_pair_window_1s_map_routes_200/final_safety_value.pth" \
  --seeds 101 202 303 404 505 --alarm-rate 0.01 --motion-breakdown \
  --output "$run_root/14_pair_window_1s_sigmarl_obs_200/heldout_pair_window_comparison.json"
```

## 对照配置：加入地图候选路线的车车 Value，200 轮

本车用自己的导航路线。对于每辆可见邻车，用当前的位置、航向和速度匹配公开地图路线库，
排除朝向相差超过 45° 或超出半个车道宽度的路线。保留距离接近最佳匹配的候选，按观测速度
沿路线推进 1 秒，并去除在这 1 秒内几何上重复的候选。匹配失败时用当前速度和航向直线外推。

在同一组预测时刻计算车身多圆净距。成对输入从 16 维增加到 19 维，新增最小净距（按车长归一化）、
达到最小净距的时间占预测窗口的比例，以及触及安全余量的候选比例。最后一项由候选计数得到，
每条候选具有相同权重。它表示候选集合中的风险分布。1 秒未来实际轨迹仍只用于监督。

```bash
WANDB_MODE=offline python main_training.py --method nod --config configs/current/policy_rollout_safety/13_pair_window_1s_map_routes_200.json
```

与第 12 版使用相同的冻结策略、NOD、种子、采样参数、标签、损失和训练轮数。只重新初始化并训练 Value。
共有层和原 16 维对应权重采用同种子初始化，新增三列权重从零开始学习。
训练后在同一批普通起点轨迹上比较两版，重点看 1% 安全窗口报警率下的预警召回（整体与转向组）。
输出中的 `map_routes` 分别给出直线回退、单路线和多路线窗口的数量及其报警表现。

```bash
run_root=checkpoints/nod_policy_rollout_safety_legacy_4cars/seed5080868027432654403
python -m scripts.monitor_safety_value "$run_root/13_pair_window_1s_map_routes_200/"

python -m scripts.evaluate_cbf_safety_value_refit \
  --config configs/current/policy_rollout_safety/13_pair_window_1s_map_routes_200.json \
  --before "$run_root/12_pair_window_1s_lower_bound_200/final_safety_value.pth" \
  --seeds 101 202 303 404 505 --alarm-rate 0.01 --motion-breakdown \
  --output "$run_root/13_pair_window_1s_map_routes_200/heldout_pair_window_comparison.json"
```

## 对照配置：用截断窗口的已知危险训练车车 Value，200 轮

```bash
WANDB_MODE=offline python main_training.py --method nod --config configs/current/policy_rollout_safety/12_pair_window_1s_lower_bound_200.json
```

从与 11 相同的 Actor、任务 Critic、NOD 和采样状态开始，使用相同种子重新初始化 Value。
完整窗口继续回归 1 秒峰值。截断前已经观测到危险的车辆对加入正样本组，使用
`max(0, 已观测峰值 - 预测值)^2`。截断但尚未观测到危险的窗口继续屏蔽。
`pair_lower_bound_samples` 记录补回的样本，`pair_lower_bound_early_warning_samples` 记录其中当前仍安全的样本。
训练日志的 MAE 和召回率沿用完整窗口口径。

```bash
python -m scripts.monitor_safety_value checkpoints/nod_policy_rollout_safety_legacy_4cars/seed5080868027432654403/12_pair_window_1s_lower_bound_200/
```

训练完成后，用独立种子的普通起点采集一批共同轨迹，比较 11 和 12 在相同 1% 安全窗口报警率下的预警召回。
报告同时给出零阈值结果和每个种子的样本数。1% 对应这批数据上的经验 ROC 点。
第 11 版训练 100 轮，第 12 版训练 200 轮，最终权重的差异同时包含训练轮数与下界监督的影响。

```bash
run_root=checkpoints/nod_policy_rollout_safety_legacy_4cars/seed5080868027432654403
python -m scripts.evaluate_cbf_safety_value_refit \
  --config configs/current/policy_rollout_safety/12_pair_window_1s_lower_bound_200.json \
  --before "$run_root/11_pair_window_1s_value_100/final_safety_value.pth" \
  --seeds 101 202 303 404 505 --alarm-rate 0.01 \
  --output "$run_root/12_pair_window_1s_lower_bound_200/heldout_pair_window_comparison.json"
```

可加 `--motion-breakdown` 按邻车实际运动拆分结果。分组检查从预测时刻到首次侵犯安全余量
（安全窗口则到窗口结束）之间是否出现至少 15° 的转向或 0.2 m/s 的速度下降。
各组使用全体窗口匹配得到的阈值，因此 1% 报警率对应整体统计。
报告的 `turn_cues` 进一步检查转向预警窗口在预测时刻已有的航向变化。
它分别统计 Value 输入中的历史平均转向率和上一观测步的转向率，比较方向一致、反向、幅度低于阈值以及历史缺失的窗口。
实际转向方向只用于事后分组。

## 对照配置：车车固定 1 秒风险预测，100 轮

```bash
WANDB_MODE=offline python main_training.py --method nod --config configs/current/policy_rollout_safety/11_pair_window_1s_value_100.json
```

从 `03_control_critical/final` 读取冻结的 Actor、任务 Critic 和 NOD，重新初始化 Value。
每个车辆对单独用当前至未来 1 秒内的多圆几何风险峰值做监督。当前配置包含当前帧和后续 20 步。
道路和碰撞槽位在 Value 训练中屏蔽，正负组损失权重沿用 0.5/0.5。
车辆身份变化、可见性中断和采集截断会使窗口失效。终止前的后继状态可以作为完整窗口的最后一帧。
`pair_incomplete_window_observed_positive_count` 统计已看到危险、但因窗口不完整而被排除的成对样本。

```bash
python -m scripts.monitor_safety_value checkpoints/nod_policy_rollout_safety_legacy_4cars/seed5080868027432654403/11_pair_window_1s_value_100/
```

监控曲线使用完整的 1 秒窗口，分别检查预警召回和当前已危险的召回。
安全窗口报警率衡量这套标签下的报警，比较 10 和 11 时需要用同一批 1 秒窗口重新评分。

## 对照配置：独立几何标签的 Safety Value，100 轮

```bash
WANDB_MODE=offline python main_training.py --method nod --config configs/current/policy_rollout_safety/10_independent_geometry_value_100.json
```

输出目录：

```text
checkpoints/nod_policy_rollout_safety_legacy_4cars/seed5080868027432654403/10_independent_geometry_value_100/
```

从 `03_control_critical/final` 读取并冻结 Actor、任务 Critic、NOD，沿用其采样随机状态和起点缓存，
以种子 `5080868027432654403` 重新初始化 Value，训练 100 轮。
不加载 09 的 Value。注意力、GRU、13/16 维输入与采样规模沿用 09；道路几何与奖励不变。

本次修改仅由 `safety_value_label_mode=independent_geometry` 启用，旧配置保持原逻辑：

1. 只学习按邻居身份排列的成对几何风险和一个道路风险。删除实际碰撞回归头；
   为兼容公共张量布局，最后保留一个恒零、始终无效的槽位，不参与标签传播、损失、门控。
   `collision_samples=0` 表示没有这个任务，不表示没有碰撞或漏报。
2. 物理约束 g 仍来自既有净间距，零点不变。标签变换为
   `h=clip(g+0.5,-1,1)`（g>0），否则 `h=clip(g-0.5,-1,1)`。
   0.5 是无量纲监督间隔，不是距离缓冲。该变换在零点跳变，不能据此宣称控制平顺或安全保证。
3. 每个约束独立多步回传：`B=max(h,(1-gamma)*h+gamma*tail)`，
   保留 gamma=0.99、lambda=0.95，移除跨约束最大即时量对本目标的直接混合。
   这是 DGPPO 的成对适配，不是官方默认混合约束目标。
4. 保留未来 2 秒已观测危险下界，使用同一 h 尺度；仅在下界为正时提高目标，
   不把未观测完整的未来当作安全。身份变化、可见性和终止掩码仍然生效。
5. 正目标/非正目标组损失权重改为 0.5/0.5。每批为 3 条普通、1 条困难完整轨迹，
   不重复、不丢弃轨迹，批内缺失的正负类别仍按真实样本处理。

物理碰撞继续记录为诊断：`physical_contact_count` 统计后继状态（包含终止前）发生实际接触的样本；
`physical_contact_geometry_uncovered_count` 统计未被任一非自身成对几何量或道路量判为危险的接触；
`physical_contact_unobservable_count` 则记录几何上覆盖、但相应邻车当前不可见的接触。
若覆盖存在缺口，先检查几何标签，不直接进入控制微调。本阶段主动禁止 Actor 安全更新。

另开终端看实时曲线：

```bash
python -m scripts.monitor_safety_value checkpoints/nod_policy_rollout_safety_legacy_4cars/seed5080868027432654403/10_independent_geometry_value_100/
```

新模式自动显示成对风险与道路风险的召回、以及安全窗口正预测比例。
MAE 使用新的标签尺度，不能与 09 的 MAE 数值直接比较；相同物理事件上的预警指标更适合对照。
现有 `scripts.evaluate_cbf_safety_value_refit` 也支持新旧标签尺度的比较：
对齐物理 g 和身份，分别计算各自 Value 残差，仅比较双方共同有效的风险输出。

## 已完成的基础训练：纯 Actor–Critic

基础训练不包含 NOD 和 Safety Value。本次已完成 250 轮，最佳采集奖励约为 3.00；
后续固定读取该模型，不需要重新训练基础策略。
使用独立配置 `configs/current/policy_rollout_safety/00_ppo.json`：

- 4 车、250 轮，种子 `5080868027432654403`，从随机权重开始。
- 仅 Actor 和任务 Critic 参与 PPO；关闭 NOD、意见消息、安全 Critic、Safety Value、
  安全优势门控、动作空间违反量训练、优先级协调和死锁 Critic。
- 保留当前 CBF 任务奖励（`cbf_vehicle`）、每车 3 个覆盖圆和 0.02 米缓冲。
  CBF 在此仅是由实际运动计算的奖励项，不额外创建安全网络。
- 恢复与旧 `configs/current/ppo_cbf_vehicle.json` 完全相同的基础训练设置：
  `road_safety_geometry="legacy"`，使用参考车道左右边界的接近惩罚、车身与边界相交判定，
  任一车辆碰撞时结束训练回合。不增加新的路径偏差奖励。
- 纯 PPO 配置解析后的全部参数与旧 CBF PPO 一致，只有输出目录不同。
- PPO 仍为每轮 4096 帧、每段 128 步、60 个 epoch，学习率 2e-4。
  不创建 Safety Value 的额外确定性轨迹采样环境。

在项目根目录、激活 `sigmarl-nod` 环境后执行：

```bash
python main_training.py --method ppo --config configs/current/policy_rollout_safety/00_ppo.json
```

输出目录独立于之前的 CBF PPO、NOD 和 Safety 权重：

```text
checkpoints/ppo_cbf_legacy_4cars/seed5080868027432654403/
```

训练后可用最佳奖励模型进行可视化：

```bash
python main_testing.py --method ppo --model-path checkpoints/ppo_cbf_legacy_4cars/seed5080868027432654403/ --scenario intersection_3 --env-seed 101 --no-speed-print
```

## 上一版：邻居注意力与 Value 自身的 GRU

本次在 05 的紧凑输入基础上加入两项结构改进，输入、物理风险标签、损失函数和固定行为策略保持原设置：

1. **邻居注意力**：本车编码与每条可见车辆对编码拼接，经 `128 → 32 → 1` 的 Tanh 打分网络，
   对可见邻居执行 softmax 后加权汇总。输出层从零初始化，因此初始权重等同平均池化。
   自身、不可见邻居的权重为零；没有邻居时汇总为零。
   各车辆对的直接编码仍送入对应风险头。这是 Value 的汇总权重，不是 NOD 的 A 或 β。
2. **Value 自身的 GRU**：本车编码 64 维与邻居汇总 64 维输入 `GRUCell(128,64)`。
   每个本车维护一个隐藏状态，输出头同时读取本车编码、GRU 输出，以及对应车辆对的直接编码。
   Actor 没有增加 GRU，也不需要改变 Actor 输入或 NOD 动力学。

完整结构：

```text
本车 13 维 → 编码 64 ───────────────┐
                                   ├→ GRU(128→64) → 本车级历史表示
车辆对 16 维 → 编码 64 → 注意力汇总 ┘                 ↓
             └──────────────────────→ 成对风险头、本地风险头
```

GRU 使用完整的 128 步连续轨迹进行反向传播，不把历史帧随机打散。
每轮仍为 32 个环境 × 128 步、4 个训练 epoch；每个 minibatch 为 4 条轨迹（约 512 帧）。
每条采样轨迹从环境 reset 开始，初始记忆为零；回合结束和本车 generation 改变后清零。
该 GRU 是本车级环境记忆，不是按邻居身份维护的 GRU；邻车身份、可见性和标签连续性仍由原掩码处理。
序列内不存在未来输入，后继值使用“处理当前状态后的隐藏状态 + 后继观测”计算，
而不是把后继状态单独从零记忆开始预测。该阶段只训练 Value，不把新 Value 用于 Actor 安全更新。

配置及用途：

| 配置 | 邻居汇总 | Value 记忆 | 输出子目录 |
|---|---|---|---|
| `05_compact_value.json` | 平均 | 无 | `05_compact_value/` |
| `06_attention_value.json` | 注意力 | 无 | `06_attention_value/` |
| `07_attention_gru_value.json` | 注意力 | GRU 64 | `07_attention_gru_value/` |
| `09_attention_gru_value_100.json` | 注意力 | GRU 64 | `09_attention_gru_value_100/` |

**09、10 和 11 为已完成的 100 轮对照，当前执行顶部的 12 配置。**
07 保留为已完成的 20 轮实验；06 保留为可选结构消融。
05、06、07 都固定读取 `03_control_critical/final` 的 Actor/Critic/NOD，
从同一采样随机状态及起点缓存开始，各自重新初始化 Value 后训练 20 轮。
09 与 07 仅有训练轮数和输出目录两项差异：仍从 `03_control_critical/final` 读取冻结的
Actor/Critic/NOD 及采样状态、起点缓存，Safety Value 在线网络、目标网络和优化器从头初始化，
不继承 07 已训练的 Value。随机种子仍为 `5080868027432654403`。
因此“从头”指本次 Value 实验，不是重新训练基础策略或 NOD。
06 与 05 的共同编码器/输出头采用相同初始权重，仅增加注意力参数；07 再增加 GRU。
各版本的网络契约不同，不能把旧 Value 权重直接加载到新结构。

```bash
python main_training.py --method nod --config configs/current/policy_rollout_safety/09_attention_gru_value_100.json
```

输出到：

```text
checkpoints/nod_policy_rollout_safety_legacy_4cars/seed5080868027432654403/09_attention_gru_value_100/
```

训练后，继续查看 `final_data.json` 的普通起点车车预警召回、正目标误差与安全窗口正预测比例。
`recurrent_sequence_training=1` 表示启用了整段序列训练。不要将固定策略的采集奖励作为 Value 改善的指标。

实时曲线不必依赖 W&B：新启动的训练会在输出目录逐轮写入 `training_metrics.jsonl`。
另开一个终端运行以下命令，窗口每 5 秒刷新一次（指标在每轮结束时更新）：

```bash
python -m scripts.monitor_safety_value checkpoints/nod_policy_rollout_safety_legacy_4cars/seed5080868027432654403/09_attention_gru_value_100/
```

W&B 网络不可用时，在训练命令前加 `WANDB_MODE=offline`，本地监控仍然工作。
W&B 初始化失败后本次训练不再重试；本地指标在调用 W&B 前写入。
已运行的旧进程不会自动加载此修改，不能用监控脚本读取它尚未生成的 JSONL 文件。
`--once` 可将已有本地指标保存为输出目录中的 `training_curves_live.png`。

如需独立预测对照，现有脚本已支持不同结构及 GRU 的后继隐藏状态：

```bash
python -m scripts.evaluate_cbf_safety_value_refit \
  --config configs/current/policy_rollout_safety/09_attention_gru_value_100.json \
  --before checkpoints/nod_policy_rollout_safety_legacy_4cars/seed5080868027432654403/05_compact_value/final_safety_value.pth \
  --seeds 101 202 303 \
  --output checkpoints/nod_policy_rollout_safety_legacy_4cars/seed5080868027432654403/09_attention_gru_value_100/prediction_comparison.json
```

该对照比较两项改进的整体效果；若要单独归因 GRU 的作用，再使用可选的 06。
安全窗口正预测比例只是有限时域参考，不能等同于更长未来风险的严格误报率。

## 上一版：紧凑物理输入的 Value 单独训练

使用 `configs/current/policy_rollout_safety/05_compact_value.json`，仍从
`03_control_critical/final` 读取 Actor、任务 Critic、消息编码器和 NOD 并全部固定。
只重新初始化、训练 Safety Value 20 轮，不重复基础策略训练，不进行控制微调。
奖励、三个风险头、DGPPO 轨迹标签、2 秒已观测正风险下界、stratified_mse、
75% 普通 / 25% 关键起点、网络宽度 64 均沿用 04。继续读取与 04 相同的采样随机状态和起点缓存。

本次改动只重构 Value 输入，不再把原始 Actor 观测、64 维 NOD GRU 隐状态或 Actor 消息整段拼入。

| 输入 | 内容 | 维度 |
|---|---|---:|
| 本车运动 | 车体坐标速度 2、实际角速度、0.5 秒历史纵向加速度估计 | 4 |
| 本车道路几何 | 横向偏差、航向误差 sin/cos、三参考点预瞄曲率、左右车身有符号净距 | 6 |
| 本车策略意图与接触 | 当前固定 Actor 的确定性速度/转角意图 2、实际接触标志 | 3 |
| 车辆对相对运动 | 本车坐标系相对位置/速度 4、相对航向 sin/cos、邻车角速度/纵向加速度估计 | 8 |
| 车辆对几何 | 当前覆盖圆净距、接近速度、2 秒匀速/固定航向下最小覆盖圆净距及对应时间 | 4 |
| 车辆对状态与意见 | 实际成对接触、运动历史有效标志、z、归一化意见方差 | 4 |

因此每车节点为 **13 维**，每条车辆对边为 **16 维**。位置按感知距离归一化，
速度按最大速度归一化，车道偏差/车身净距按车长归一化，角速度按“车长/最大速度”归一化，
加速度按“0.5 秒/最大速度”归一化，曲率乘车长，预估相遇时间除以 2 秒。
连续量截断到 [-5,5]。方差使用 `variance/(1+variance)`；无有效意见时 z=0、不确定性=1。
方差只是意见特征，不作为可校准风险下界。

邻车运动只从连续可见、身份一致的历史估计，不读取邻车私有参考路径或计划动作。
重生、环境时钟复位、离开感知范围均切断历史；重复查询同一状态不推进历史。
使用世界航向增量（等价于补偿本车转动后的局部观测），避免把本车转弯误算为邻车转动。
有效历史不足时运动估计置零，由有效标志区分“未知”与“确实静止”。
短时几何外推只作为输入特征，风险监督仍来自实际策略轨迹。

策略意图取同一物理状态下 TanhNormal 的确定性输出，先于任何 PPO 更新生成并脱离梯度。
后继状态也用相同冻结策略和因果 NOD 缓存计算，不使用实际采样动作或后续真实动作。
网络仍是共享边编码器 + 本车编码器 + 局部掩码池化 + 成对/本地风险头，没有新增循环网络。
本地第三头预测的是**车车或道路实际接触的联合风险**。

执行：

```bash
python main_training.py --method nod --config configs/current/policy_rollout_safety/05_compact_value.json
```

输出：

```text
checkpoints/nod_policy_rollout_safety_legacy_4cars/seed5080868027432654403/05_compact_value/
```

输入维度变化使旧 Value 权重不兼容，因此只重新初始化 Value；旧控制模型和 04 的结果保留。
`final_data.json` 继续记录普通/关键起点的正目标数量、拟合前召回率、MAE，以及 `postfit_*`。
优先看普通起点各风险头的漏报与误差，同时检查完整安全窗口的误报，避免仅把所有预测抬高。
拟合后的同批指标只能反映训练拟合，不能当作独立预测性能。

训练后可用已有比较脚本，在完全相同的新种子策略轨迹上对照 04：

```bash
python -m scripts.evaluate_cbf_safety_value_refit \
  --config configs/current/policy_rollout_safety/05_compact_value.json \
  --before checkpoints/nod_policy_rollout_safety_legacy_4cars/seed5080868027432654403/04_value_refit/final_safety_value.pth \
  --seeds 101 202 303 \
  --output checkpoints/nod_policy_rollout_safety_legacy_4cars/seed5080868027432654403/05_compact_value/prediction_comparison.json
```

两套 Value 分别使用自己的输入编码，但物理标签、身份、有效掩码必须完全一致。
比较脚本报告 2 秒风险窗口中的召回率和完整安全窗口中的误报率；正例很少的头需要结合样本量解读。
这次比较用于判断新候选是否更实用；旧 Value 有更长训练历史，不能据此直接作严格的等预算结构消融结论。

## 上一版：固定 60 轮控制模型，单独修正 Value 拟合

03_control 已完成。本次只处理 Value 预测，使用新增的 04_value_refit.json：
从 03_control_critical/final 完整模型组初始化，固定 Actor、任务 Critic、消息编码器、NOD，
只训练 Value 20 轮。奖励、几何标签、网络结构和控制更新规则保持原定义；关闭本阶段 Actor 安全更新。
延续 75% 普通 / 25% 关键起点、2 秒正风险下界及已有起点缓存。

定位依据：控制训练后 10 轮，实际用于损失的道路正样本中普通/关键起点为 82/2870，
接触正样本为 629/3078。原有 grouped_mse 将两类来源混合，关键起点占了约 97%/83% 的对应正样本。
普通起点正目标 MAE 为道路 0.559、接触 0.857，关键起点则为 0.070、0.209。
同时，2 秒内已观察到正风险却得到非正目标的计数为零：现阶段主要缺口是预测拟合与分布差异，
不是继续延长已设定的正风险标签窗口。上述是训练诊断，不能单独证明所有漏报的因果来源。

新增 opt-in 的 safety_value_loss_mode="stratified_mse"：
先按车车/道路/接触头等权，再按正/非正目标分配 0.25/0.75，最后在每个符号组内
按普通/关键来源分配 0.75/0.25。这样危险缓存的正样本不能仅因数量多就挤占普通起点正样本的拟合。
某个小批次缺失一种来源或符号时，只对存在的真实样本归一化，不伪造标签。
这是有意改变拟合分布权重，不是对自然交通风险的无偏估计，也不保证召回一定提升。
原 grouped_mse 和旧配置行为保留；目标 y、正风险下界与网络输出的物理定义均不改变。

执行：

```bash
python main_training.py --method nod --config configs/current/policy_rollout_safety/04_value_refit.json
```

结果位于：

```text
checkpoints/nod_policy_rollout_safety_legacy_4cars/seed5080868027432654403/04_value_refit/
```

原有 normal_* / challenge_* 继续报告拟合前误差；新增 postfit_normal_* / postfit_challenge_*
是在同一批固定目标上拟合后的诊断，用于区分“当前批都拟合不好”和“新轨迹泛化不好”。
拟合后结果不视为独立评估。查看普通起点召回时必须同时看误报与样本计数，不能只看总体损失。
本阶段控制器固定，视频中的车辆行为不会因 Value 补训改变；训练结束后先检查 Value，暂不继续控制训练。

## 已完成：20 轮 Value 热身与 60 轮控制微调

接续链路固定为：

```text
ppo_cbf_legacy_4cars/.../reward3.00
  → 01_auxiliary/final
  → 02_value_warmup_critical/final
  → 03_control_critical
```

| 阶段 | 轮数 | Actor / 任务 Critic / 消息编码器 | NOD | Safety Value | 安全信号进入 PPO |
|---|---:|---|---|---|---|
| 01_auxiliary | 30 | 加载基础策略；全部冻结 | 随机初始化，监督学习 | 随机初始化，独立确定性轨迹拟合 | 关闭 |
| 02_control.json：本次 Value 热身 | 20 轮 | 继承辅助阶段；全部冻结 | 继承并冻结参数，在线意见仍演化 | 继承辅助阶段 Value，继续拟合 | 关闭 |
| 03_control.json：控制微调 | 60 轮 | 更新 Actor、任务 Critic 和消息编码器 | 冻结参数，在线意见仍演化 | 继续跟踪当前策略 | 开启，微调前 10 轮渐增 |

两阶段均为 4 车、CPM_mixed 交叉口分布、种子 5080868027432654403。
任务奖励、道路边界、碰撞/终止逻辑及基础观测与纯 PPO 对齐；
保留 NOD/消息、Safety Value 与安全微调相关差异。
NOD/Safety 内部使用多圆几何；任务 CBF 奖励在各分支中均使用每车 3 个覆盖圆。
每轮 4096 环境帧、32 环境、每段 128 步（6.4 秒）。
辅助及控制阶段均另设 32 个独立环境，每轮采集 128 步确定性策略轨迹训练 Value。
辅助阶段采用显式 auxiliary_only 模式：扩展 Actor 第一层时将新增消息/上一动作输入列置零，
并冻结 Actor、任务 Critic 与消息编码器，避免随机 NOD 改变基础动作分布。
辅助阶段的奖励不是 NOD/Value 学习质量的直接指标，不要求这 30 轮任务奖励持续上升。
两阶段都采用分组 MSE。已完成的辅助阶段使用 0.5 秒正风险下界；
本次控制阶段将其扩展至 2 秒，并启用下述关键交互起点采样，不需要重跑基础与辅助阶段。

基础与辅助阶段已经完成。辅助阶段命令仅保留作为记录，不需要重新执行：

```bash
python main_training.py --method nod --config configs/current/policy_rollout_safety/01_auxiliary.json
```

20 轮 Value 热身已经完成，以下命令仅保留作为记录，不需要重新执行：

```bash
python main_training.py --method nod --config configs/current/policy_rollout_safety/02_control.json
```

热身配置 n_iters=20、safety_barrier_warmup_batches=20，已完成 640 次 Value 优化、81,920 帧采样。
检查权重确认 Actor、任务 Critic、NOD 与辅助阶段结束时逐张量一致。
普通起点前/后 5 轮的 2 秒车车提前预警召回为 36.6%/52.6%，
窗口误报比例为 6.74%/0.43%；这是不同轨迹上的拟合前诊断，并非最终权重独立测试，
窗口计数也不等于独立事件数。此次不再延长纯热身，改为在策略更新时继续训练 Value。

现在只执行后续控制微调：

```bash
python main_training.py --method nod --config configs/current/policy_rollout_safety/03_control.json
```

该配置固定读取 02_value_warmup_critical/final 完整权重组，训练 60 轮，
safety_barrier_warmup_batches=0，不重复热身。NOD 参数继续冻结；Actor、任务 Critic、
消息编码器与 Value 继续学习。任务奖励、4 车密度、种子和已有学习率不变。
安全惩罚权重、任务优势门控强度及意见 α 跨度在前 10 轮从 10% 增至完整强度。
这表示允许控制器开始学习，不代表 Value 已具备安全保证。

training_init_continue_value_sampling=true 会保留热身后的 Value 采样随机流与兼容的关键起点缓存。
不重放旧动作或 GRU 状态，每批仍使用当前策略/NOD 重新形成轨迹与上下文。
控制阶段重新创建优化器，拟合计数从零计入本阶段；由于热身阈值设为零，不会重新冻结控制器，
安全信号的渐增进度也从本阶段第 1 轮开始。基础、辅助及热身模型保留。
不需要执行旧的 01_joint.json。
01_joint.json 保留为从零联合训练的备选，已不属于本接续链路。

统一输出根目录：

```text
checkpoints/nod_policy_rollout_safety_legacy_4cars/seed5080868027432654403/
├── 01_auxiliary/
│   ├── final_policy.pth
│   ├── final_critic.pth
│   ├── final_nod.pth
│   ├── final_safety_value.pth
│   └── final_data.json
├── 02_value_warmup_critical/
│   └── final_policy / critic / nod / safety_value.pth 与 final_data.json
└── 03_control_critical/
    └── final 完整模型组，以及最佳奖励对应的 reward* 完整模型组
```

热身从辅助阶段 final 加载；控制微调从热身 final 加载，safety_value_fresh_init=false。
Value 权重保留，采样缓存延续；已完成的 20 轮热身不重复。
控制学习率为 Actor/任务 Critic 1e-5、消息编码器 3e-5、Safety Value 3e-4；
PPO KL 提前停止阈值为 0.005。

已完成的热身以 final 完整模型组作为后续初始化来源。
可能保存的最佳奖励模型为产生该轮轨迹的更新前权重；final 保存末次优化后的权重。
final_data.json 明确标注最后一轮采集奖励不是最终权重重新评估的分数，并记录初始化来源。
不混用不同轮次的 Actor、NOD 和 Value。当前接续候选尚无训练后的正式性能结论。

## 本次优化：关键交互起点与 2 秒风险下界

仅改变独立 Safety Value 采样与监督；任务奖励、道路语义、Actor 结构、PPO 普通起点、
安全惩罚权重及意见方差阈值保持原配置。NOD 参数冻结，Value 与控制器按上表更新。

- 32 个 Value 环境中，24 个始终使用普通起点，8 个允许从缓存恢复关键起点。
  缓存为空时回退普通起点；因此 25% 是分配比例，实际恢复帧比例单独记录。
- 危险缓存分别保存车辆接触前、道路约束违规前最多 2 秒的全车物理状态。
  起点必须仍安全且有限，身份连续；不跨重生或回合终止拼接历史。
- 另建成功避让缓存：起点存在可见邻车的物理碰撞预测（沿用多圆 TTC，预测范围 2 秒），
  随后完整观察 2 秒，无任何物理约束违规或重生/终止；最后 0.25 秒该车辆对的
  碰撞预测已消失，且两车中心距离比起点增加超过半个车长。
  双方原地停车不会仅因 TTC 变大被认定为成功；不完整窗口也不计入成功。
  这是用于选择训练起点的操作性判据，不是对避让意图的监督标签。
- 在已有数据的接触、道路、成功避让三类缓存间等概率选择，再在类内随机选择。
  每类每回合每批最多入库一次；每类容量 128。保存完整物理场景及路线索引，
  不重放旧动作、旧 Value 目标或旧 GRU 状态；恢复后用当前冻结 NOD 重新形成历史。
- 使用完整连续时间轨迹，dt=0.05 秒，不压缩时间、不训练对抗车辆。
  这只是借鉴 D2RL 的关键场景采样思想，不实现其背景车策略或重要性采样估计。
- 正风险下界只采用实际观测到的物理风险，最多覆盖未来 40 步；成功起点不被赋予正标签。
  λ 目标保留，只有观察到正风险且其下界更高时才提高回归目标。

日志中的 `normal_*` 为普通起点环境，`challenge_*` 为允许缓存恢复的环境；
后者在缓存为空时也包含普通起点，不应解读成全部都是危险轨迹。
`challenging_start_frame_ratio` 表示实际缓存恢复帧占比，
`collision/road/resolved_starts_added` 与对应 `*_start_buffer_size` 记录缓存来源。
原有后缀诊断继续保留；新增 `window_*`、`normal_window_*`、`challenge_window_*`
明确报告 2 秒范围内的预警召回和误报。未观察完整 2 秒且无正风险的窗口不计作负样本。
这些都是拟合前训练诊断，不是独立测试集结果，也不能把关键采样组与普通组直接合并为自然碰撞率。
意见侧新增 applied / variance_blocked / imminent_blocked 比率，分母为意见可用且处于安全侧的
有效车辆对；阻断原因可以重叠。它们用于确认原有方差门槛是否使自适应 α 很少生效。

已完成热身位于 `02_value_warmup_critical/`；新控制结果写入 `03_control_critical/`，
与旧 `02_control/`、`02_control_critical/` 隔离；历史权重保留。
本次单元及小规模接续测试只能确认采样、恢复、标签和冻结链路，不能预先确认性能提升。

## 统一瞬时风险的物理含义

约定 \(g\leq0\) 为满足约束，\(g>0\) 为违反。

车车风险仍使用现有每车 3 个覆盖圆。设两车所有圆对净空的最小值为 \(d_{ij}\)，
固定缓冲 \(b=0.02\,\mathrm m\)，固定几何归一化尺度 \(s_d\)：

\[
g_{ij}=\max\left(-1,\frac{b-d_{ij}}{s_d}\right).
\]

它衡量当前车身间隔，尚不区分未来相向、平行或转弯冲突。
未来运动的区别由策略轨迹和 Value 学习，而不是修改此时的距离阈值。
意见不改变覆盖圆、车身尺寸、缓冲或这个标签。

当前执行链路的三份配置统一采用 **road_safety_geometry="legacy"**：

- 任务道路接近惩罚使用原有参考车道左右边界距离，保留 2 厘米的惩罚范围和 0.2 权重。
- 碰撞使用车身矩形与参考车道左右边界的相交判定，沿用既有地图的容差设置。
- 训练时发生车车或道路碰撞，整个环境回合结束；测试仍沿用原有单车重生逻辑。
- Safety Value 的道路风险也恢复原有车道边界距离定义，`safety_boundary_margin=0.01`，
  `safety_road_scale=null`，不启用物理路面分支的额外归一化。

这里的参考车道边界与实际路缘并非同一概念；恢复这套定义是为了与旧 CBF PPO 保持一致。
物理路面并集实现及其资产保留，但本训练分支不启用，也不删除之前的训练结果。

实际接触头保留：发生车辆或道路接触取 \(+1\)，否则取 \(-1\)。
它与成对净空头、道路间隔头并存；后两者可在真实接触之前提供风险信号。

## Safety Value 的输入与策略轨迹标签

物理输入仍为本车观测、当前道路/接触风险，以及可见邻车的局部运动特征。
新增 **safety_value_opinion_context=true**：

1. 每条邻居边加入缓存的 GRU 历史 64 维、风险特征 6 维、注意权重 \(A\) 和意见 \(z\)，共 72 维。
2. 另加 1 维可用性标识，区分“没有可靠历史”与“已知中性意见”。
3. 按车辆 ID 和生命周期编号对齐；重复身份、缺失、无效或过期缓存不当作已知意见。
4. 所有输入从 NOD 梯度图分离，Value 损失不会反向训练 NOD。

网络保持共享边编码、邻居掩码平均池化与本车编码，隐藏宽度均为 64。
成对头输出每辆可见邻车的 \(V_{ij}\)，本地头输出道路及接触 Value。
只扩展原边编码器输入，没有另建一个意见网络。每辆车只使用本地可观测特征。

采集一次轨迹后，在任何 PPO/NOD 更新之前固定输入：
当前状态 \(S_t\) 使用选择当前动作时的缓存；
后继 \(S_{t+1}\) 使用相同物理状态对应的下一帧缓存。
轨迹尾部临时复制 NOD 历史处理最后一个后继，随后恢复在线历史，不采样额外动作。
生命周期变化和真实终止会阻断跨车/跨回合状态拼接；
缺失上下文保留“不可用”标识，不通过未来监督标签补齐。

训练复用 DGPPO 风格非线性多步最大风险 λ 回归：
对整段可用确定性策略轨迹构造目标，\(\gamma=0.99,\lambda=0.95\)。
截断使用更新前 Value 自举；真实终止使用最后物理状态；重生后的车辆不接入原车辆目标。
它不是“精确预测未来 6.4 秒”：当前批次可见后缀长度不同，
更远的风险由自举近似，而且取决于当前策略。

控制阶段使用 2 秒观测风险下界，避免已观察到的正风险被回归目标压到安全侧
（已完成的辅助阶段仍记录为 0.5 秒）：

\[
f_{t,h}=\max_{1\leq k\leq H_{t,h}}\gamma^k[g_{t+k,h}]_+,\qquad H_{t,h}\leq40.
\]

仅 \(f_{t,h}>0\) 时将目标提高到 \(\max(y^\lambda_{t,h},f_{t,h})\)。
这是本项目沿用的正风险监督修正，并非原始 DGPPO 的额外保证。
损失按车车、道路、实际接触三组等权平均；
每组内有正/非正目标时，以 0.25/0.75 权重计算 MSE，保留 \(1/2\) 系数。
目标分离梯度，第二阶段每轮独立优化 Value 4 个 epoch。

## 意见如何影响 Actor

意见继续来自现有 NOD：几何责任/缓解证据，固定 \(b=0,s=1\)，
监督学习风险注意、GRU 历史和证据误差尺度
（**nod_variance_supervision="evidence_error"**）。
第二阶段固定这些参数，但在线状态仍按车辆运动更新。

两条控制路径：

- 在线意见/历史 → 现有消息编码器 → Actor 的即时动作分布。
- 当前意见 → 成对约束系数 \(\alpha_{ij}\) → Safety Value 违反量 → PPO Actor 优势。

设第二阶段已完成 Value 拟合批数为 \(k\)。前 10 轮固定 Actor、任务 Critic 和消息编码器，
不施加安全优势。随后 \(r=\min(1,(k-10+1)/10)\)。在当前物理和 Value 都处于安全侧，
意见有效、\(|z|>0.1\)、方差不超过 0.25、TTC 不小于 0.5 秒时：

\[
\alpha_{ij}=10+2r z_{ij}.
\]

其余情况使用 10。道路与实际接触头始终固定为 10。
取更大的 \(\alpha\) 在 \(V<0\) 时允许风险更快接近零；
它不是让邻车承诺承担一个精确避让份额。

使用同一套固定的 Value 计算本次随机策略实际转移：

\[
C_{t,h}=\frac{V_h(S_{t+1})-V_h(S_t)}{0.05}+\alpha_{t,h}V_h(S_t).
\]

以 \(I_i=\mathbf1\{\exists h:C_{t,h}>0\}\) 门控本车任务优势，
并施加有界风险惩罚：

\[
P_i=\min\left(\frac{\max_h[C_{t,h}+0.01]_+}{5},1\right),\qquad
\widetilde A_i=(1-r I_i)A_i^{\rm task}-0.2rP_i.
\]

只对满足可见性和身份连续性规则的约束计算有效信号。
沿用现有逻辑：未知后继不能作为全部安全的证明，但已知违反可以保留。
PPO 不通过 \(V,z,\alpha\) 或监督标签求梯度；任务 Critic 仍学习任务回报。
Safety Value 在自己的确定性轨迹上更新。
新配置关闭 action-envelope 训练项、执行时动作过滤、执行器限幅与附加平滑损失。
原来的 CBF 任务奖励保留；其中的局部运动计算不等同于策略轨迹 Value。

## 最少的检查与可视化

无需单独运行长验证阶段。20 轮 Value 热身已完成，当前控制配置不再重复热身。
关键日志包括：各类目标正风险占比、正风险漏判/低估指标、观测下界抬高计数、
barrier_enabled/ready/ramp/weight、opinion_alpha_effective_span、
opinion_applied_count、opinion_pair_flip_rate、opinion_advantage_changed_rate、
actor_updates 与 KL 提前停止。它们是机制/训练采样诊断，不是独立测试结果。

训练完成后，用现有可视化入口：

~~~bash
python main_testing.py --method nod \
  --model-path checkpoints/nod_policy_rollout_safety_legacy_4cars/seed5080868027432654403/03_control_critical \
  --checkpoint final --scenario intersection_3 --env-seed 101 --no-speed-print
~~~

同样可以把模型路径改为 01_auxiliary，在同场景/种子下比较。
界面保留 A1 对邻车的 \(z/\alpha\)，以及道路风险 g/V；
α 显示读取该权重的渐增状态，不会把未完全启用的跨度显示成满跨度。
视频及数据路径由 [Test output] 输出，位于对应模型目录的 visualization/ 中。
上述命令显式选择 final，展示 60 轮微调结束后的完整模型组。
省略 --checkpoint 或指定 --checkpoint best 时，仍选择最高奖励模型；当前 reward3.07 来自第 2 轮，不能代表第 60 轮策略。

优先观察车辆沿参考车道行驶、相邻会车不过度减速、
真正交叉冲突能提前调整动作，并结合碰撞、速度与堵塞判断性能。
本次恢复 legacy 定义，参考车道边界仍可能对应内部划分线；不再宣称只统计实际路缘接触。
接口测试通过只说明实现链路与语义成立；正式性能需根据训练后的数据确认。

本次配置恢复旧 CBF PPO 的任务环境，替代此前物理路面并集训练分支。
旧目录 ppo_cbf_physical_4cars、nod_policy_rollout_safety_4cars 及 nod_policy_rollout_safety 中的模型保留；
运行中的旧进程不会自动读取修改；基础 PPO 与辅助学习均已完成，20 轮 Value 热身也已完成，现在只需执行上述 03_control.json 命令。
可视化车辆数仍由所选测试场景决定，4 车只限定训练密度。
