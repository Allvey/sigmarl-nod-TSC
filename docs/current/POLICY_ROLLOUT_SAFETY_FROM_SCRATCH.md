# CBF 基础训练与 NOD / 策略轨迹 Safety Value 接续训练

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

## 当前执行：辅助学习 30 轮，再控制微调 70 轮

接续链路固定为：

```text
ppo_cbf_legacy_4cars/.../reward3.00
  → 01_auxiliary/final
  → 02_control
```

| 阶段 | 轮数 | Actor / 任务 Critic / 消息编码器 | NOD | Safety Value | 安全信号进入 PPO |
|---|---:|---|---|---|---|
| 01_auxiliary | 30 | 加载基础策略；全部冻结 | 随机初始化，监督学习 | 随机初始化，独立确定性轨迹拟合 | 关闭 |
| 02_control 热身 | 前 10 轮 | 继承辅助阶段；全部冻结 | 继承并冻结参数，在线意见仍演化 | 继承辅助阶段 Value，继续拟合 | 关闭 |
| 02_control 微调 | 后 60 轮 | 更新 Actor、任务 Critic 和消息编码器 | 冻结参数，在线意见仍演化 | 继续跟踪当前策略 | 开启，微调前 10 轮渐增 |

两阶段均为 4 车、CPM_mixed 交叉口分布、种子 5080868027432654403。
任务奖励、道路边界、碰撞/终止逻辑及基础观测与纯 PPO 对齐；
保留 NOD/消息、Safety Value 与安全微调相关差异。
NOD/Safety 内部使用多圆几何；任务 CBF 奖励在各分支中均使用每车 3 个覆盖圆。
每轮 4096 环境帧、32 环境、每段 128 步（6.4 秒）。
辅助及控制阶段均另设 32 个独立环境，每轮采集 128 步确定性策略轨迹训练 Value。
辅助阶段采用显式 auxiliary_only 模式：扩展 Actor 第一层时将新增消息/上一动作输入列置零，
并冻结 Actor、任务 Critic 与消息编码器，避免随机 NOD 改变基础动作分布。
辅助阶段的奖励不是 NOD/Value 学习质量的直接指标，不要求这 30 轮任务奖励持续上升。
两阶段都直接采用分组 MSE 和 0.5 秒正风险监督下界，不需要再单独执行 Value 补训。

在项目根目录、激活 sigmarl-nod 环境后，先执行：

```bash
python main_training.py --method nod --config configs/current/policy_rollout_safety/01_auxiliary.json
```

完成后再执行：

```bash
python main_training.py --method nod --config configs/current/policy_rollout_safety/02_control.json
```

剩余共 100 轮，不需要执行旧的 01_joint.json。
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
└── 02_control/
    └── 同上，并保留最佳奖励对应的 reward* 完整模型组
```

控制阶段固定读取辅助阶段 final 的整套权重，safety_value_fresh_init=false，
不会丢弃已学到的 Value。Value 保留权重，但重置拟合计数和优化器，执行 10 轮热身。
10 轮热身是计算预算，不是 Value 可靠性证明；只有成功完成拟合才计入热身。
控制学习率为 Actor/任务 Critic 1e-5、消息编码器 3e-5、Safety Value 3e-4；
PPO KL 提前停止阈值为 0.005。

控制阶段最佳奖励模型保存产生该轮轨迹的更新前权重；final 保存末次优化后的权重。
final_data.json 明确标注最后一轮采集奖励不是最终权重重新评估的分数，并记录初始化来源。
不混用不同轮次的 Actor、NOD 和 Value。当前接续候选尚无训练后的正式性能结论。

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

保留已有 0.5 秒观测风险下界，避免短期已发生正风险被回归目标压到安全侧：

\[
f_{t,h}=\max_{1\leq k\leq H_{t,h}}\gamma^k[g_{t+k,h}]_+,\qquad H_{t,h}\leq10.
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

无需单独运行长验证阶段。辅助阶段结束后可进入控制阶段，程序内部自动完成 Value 热身。
关键日志包括：各类目标正风险占比、正风险漏判/低估指标、观测下界抬高计数、
barrier_enabled/ready/ramp/weight、opinion_alpha_effective_span、
opinion_applied_count、opinion_pair_flip_rate、opinion_advantage_changed_rate、
actor_updates 与 KL 提前停止。它们是机制/训练采样诊断，不是独立测试结果。

训练完成后，用现有可视化入口：

~~~bash
python main_testing.py --method nod \
  --model-path checkpoints/nod_policy_rollout_safety_legacy_4cars/seed5080868027432654403/02_control \
  --scenario intersection_3 --env-seed 101 --no-speed-print
~~~

同样可以把模型路径改为 01_auxiliary，在同场景/种子下比较。
界面保留 A1 对邻车的 \(z/\alpha\)，以及道路风险 g/V；
α 显示读取该权重的渐增状态，不会把未完全启用的跨度显示成满跨度。
视频及数据路径由 [Test output] 输出，位于对应模型目录的 visualization/ 中。
可视化默认使用该目录最佳奖励完整模型组，不是自动选择 final。

优先观察车辆沿参考车道行驶、相邻会车不过度减速、
真正交叉冲突能提前调整动作，并结合碰撞、速度与堵塞判断性能。
本次恢复 legacy 定义，参考车道边界仍可能对应内部划分线；不再宣称只统计实际路缘接触。
接口测试通过只说明实现链路与语义成立；正式性能需根据训练后的数据确认。

本次配置恢复旧 CBF PPO 的任务环境，替代此前物理路面并集训练分支。
旧目录 ppo_cbf_physical_4cars、nod_policy_rollout_safety_4cars 及 nod_policy_rollout_safety 中的模型保留；
运行中的旧进程不会自动读取修改；基础 PPO 已完成后，按上述辅助学习、控制微调顺序执行即可。
可视化车辆数仍由所选测试场景决定，4 车只限定训练密度。
