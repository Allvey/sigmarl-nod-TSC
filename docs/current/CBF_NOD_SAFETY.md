# 在 CBF 奖励基线上接入 NOD 与 Safety Value

本分支保留已训练的 `ppo_cbf_vehicle` 奖励与动作执行，从该策略接入历史意见和
学习型安全更新。目的为改善交互中的提前判断与避让，同时尽量保留基础策略的通行能力。
这是独立候选实验，尚无训练后的性能结论；固定的论文评估模型和默认入口保持原样。

## 两阶段训练

| 阶段 | 初始化 | 更新的网络 | 固定的网络 | 轮数 |
|---|---|---|---|---:|
| `01_auxiliary` | CBF PPO 的 `reward3.00` | NOD、Safety Value | Actor、任务 Critic、Actor 消息编码器 | 30 |
| `02_control` | 第一阶段的 `final` 全套权重 | Actor、任务 Critic、消息编码器、Safety Value | NOD | 70 |

第二阶段前 5 个成功的 Value 拟合批次仍冻结 Actor/Critic/消息编码器，
随后 10 个成功拟合批次将安全惩罚和门控一起从弱到强接入。
通常对应 5 轮热身和 65 轮控制训练；无有效拟合时热身会延长。

第一阶段使用显式的 `nod_training_mode="auxiliary_only"`，不会因 Value 热身完成而
解冻 Actor。它只允许从基础观测 Actor 迁移：复制已有网络参数，将第一层新增的
消息和上一动作输入列置零。即使 NOD 的隐藏状态、意见和消息变化，固定 Actor 的
动作分布也保持原样。训练轨迹仍随机采样动作，Safety Value 使用独立的确定性轨迹。
不会从旧奖励、旧几何实验中拼接 NOD 或 Value 权重。

初始化明确固定为：

```text
checkpoints/ppo_cbf_vehicle/seed5080868027432654403/reward3.00
```

现有的 policy/critic/data 文件已检查存在。第一阶段允许该纯 PPO 初始化没有
NOD、Safety Value 文件，并从新网络开始学习；其他训练模式仍保留严格的依赖检查。
阶段末保存 `final_policy.pth`、`final_critic.pth`、`final_nod.pth`、
`final_safety_value.pth` 和 `final_data.json`，供第二阶段直接加载。

## 保留的结构与统一的几何

保持 `cbf_vehicle` 的前进项、道路项、车车 CBF 惩罚与测试奖励，4 车训练、
CPM 交叉口分布、随机种子 `5080868027432654403`、每批 4096 帧和每回合 128 步。
不启用优先级、Deadlock、观测噪声、动作变化限幅或额外平滑损失。

NOD 与 Safety Value 改用 `vehicle_risk_geometry="multi_circle"`，和 CBF 奖励共用
每车 3 个覆盖圆、`0.02 m` 净空缓冲。安全相邻会车按车身净空而非中心距离判断。
各模块保留各自的风险函数：奖励的瞬时 CBF 违规不等同于 Safety Value 的未来最大风险。
Value 的多步预测不因当前匀速预测无冲突就被强制归零，以保留对未来转弯冲突的学习。

NOD 沿用几何证据与学习误差尺度的路线：固定 `b=0,s=1`，历史 GRU 64 维，
学习风险注意与方差；`nod_variance_supervision="evidence_error"`，目标来自
几何证据相对未来缓解监督目标的误差。第二阶段冻结整个 NOD。
本分支不新增预测头或 PPO beta，也不修改意见动力学。Actor 的消息输入可在
第二阶段学习使用这些固定特征。Safety Value 保持共享成对网络、物理风险标签、
非线性多步最大值目标和 MSE；沿用普通初始状态采样。

## 有界且渐增的 Safety 更新

仍以 `V<=0` 为安全侧，计算每个约束头的风险变化率：

\[
C_h=\frac{V_h(s')-V_h(s)}{\Delta t}+\alpha_h V_h(s),
\qquad I_i=\mathbf1\{\exists h:C_h>0\}.
\]

新增固定归一化和上限：

\[
P_i=\min\left(\frac{\max_h[C_h+0.01]_+}{5},1\right).
\]

成功拟合次数为 \(k\)、热身数为 \(k_0=5\) 时，热身期间保持任务 PPO；
完成热身后，使用

\[
r=\min\{1,(k-k_0+1)/10\},\qquad
\widetilde A_i=(1-r I_i)A_i^{\rm task}-0.2rP_i.
\]

因此，不只惩罚权重渐增，违规时对任务优势的抑制也渐增。安全惩罚的最大幅值为
`0.2*r`，这个上限不约束任务优势项或 PPO 总梯度；约束违规与物理碰撞统计不被截断。
数值异常、身份不连续等回退规则沿用原实现。

第二阶段 Actor 学习率 `1e-5`，消息编码器 `3e-5`，采样 KL 停止阈值 `0.005`。
保留 original PPO profile 的 60 个最大优化 epoch，KL 检查可提前停止。
Value 学习率 `3e-4`，每批 4 个拟合 epoch。中间 checkpoint 保存实际产生该回报的
优化前完整权重，而不是将本批回报附给更新后的模型。

## 意见调节与回退

仅在身份、代次、可见性、活动交互掩码有效，且物理 `g<=0`、预测 `V<0` 时，
允许车车约束使用：

\[
\alpha_{ij}=10+2z_{ij},\qquad |z_{ij}|>0.1.
\]

还需满足缓存的 NOD 方差不超过 `0.25`，车身缓冲接触 TTC 不小于 `0.5 s`。
当前 TTC 特征在无接触时截至预测时域上限 `2 s`，通过该检查；若输入为正无穷也按
无接触处理。缺失或无效缓存回到固定值。
几何标签、物理安全距离、道路约束与碰撞约束均不随意见放宽。

| 情况 | alpha |
|---|---:|
| 有效、安全侧、满足方差/TTC 条件、意见超过死区 | `10+2*z`，范围 `[8,12]` |
| 意见缺失、交互无效或处于死区 | `10` |
| 方差过大或 TTC 太短 | `10` |
| `g>0` 或 `V>=0` | 固定恢复系数 `10` |

方差阈值是可调的可信度启发式，不是经过覆盖率校准的安全下界。上述回退约束的是
Safety 训练系数，不能屏蔽 Actor 对邻车物理上下文的响应，也不是运行时动作修正器。
PPO、预测误差和车身圆近似均不提供无碰撞保证。

预动作方差与意见一起缓存，PPO 重放不重复推进 NOD。可视化复用同一映射规则，
回退时分别显示 `variance: fixed` 或 `imminent: fixed`，避免屏幕显示的 alpha
和训练中的实际系数不一致。

## 执行命令

在项目根目录、现有 `sigmarl-nod` 环境中，依次执行：

```bash
python main_training.py --method nod --config configs/current/cbf_nod_safety/01_auxiliary.json
python main_training.py --method nod --config configs/current/cbf_nod_safety/02_control.json
```

不必重新训练 250 轮 CBF PPO。输出独立保存到：

```text
checkpoints/nod_cbf_vehicle/seed5080868027432654403/01_auxiliary/
checkpoints/nod_cbf_vehicle/seed5080868027432654403/02_control/
```

完成后直接在原先的视频场景检查控制效果：

```bash
python main_testing.py --method nod \
  --model-path checkpoints/nod_cbf_vehicle/seed5080868027432654403/02_control/ \
  --scenario intersection_3 --env-seed 101 --no-speed-print
```

视频位于该目录的 `visualization/intersection_3/envseed101_<reward前缀>/video.mp4`。
与同种子原 CBF 视频比较车车碰撞、停滞、平均速度及速度变化；训练回报不是安全性或
平顺性的直接保证。不需要先插入额外校准阶段才能执行这两条训练命令。

训练日志中可查看 `barrier_ramp`、`barrier_weight`、`barrier_raw_positive_mean`、
`barrier_positive_mean`、`opinion_applied_count`、`opinion_variance_blocked_count`、
`opinion_imminent_blocked_count`；第一阶段还记录 `auxiliary_only_actor_frozen`。

本次离线回归覆盖策略扩展后的分布保持、辅助阶段冻结、Value 权重传递与热身重置、
邻车重排、缺失缓存回退、有界惩罚、门控渐增及可视化系数一致性。可单独执行：

```bash
python -m pytest tests/test_cbf_nod_safety.py -q
```
