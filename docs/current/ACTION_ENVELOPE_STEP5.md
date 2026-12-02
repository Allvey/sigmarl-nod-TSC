# 第五步：将动作违反量接入 PPO 训练

本文记录 `01_control.json` 的双重安全引导实验。后续简化配置见
[动作违反量控制与旁路 Safety Value](ACTION_ENVELOPE_SHADOW_CONTROL.md)：
关闭物理 Value 对 Actor 的门控、惩罚与预热依赖，独立保留其预测训练。

本阶段把第四步的意见条件预测用于训练：Actor 采样一个速度—转角动作后，
根据车辆实际执行模型计算该动作的预测净空违反量，使 PPO 降低风险动作的相对偏好。
训练时不投影、替换或重新采样动作；部署时可以直接使用训练后的 Actor。
这一项是软学习引导，不能保证所有采样动作都满足约束。

## 1. 训练链路

```text
局部历史 → 冻结 NOD → 已缓存、身份对齐的意见 z
                                  ↓
Actor 实际采样动作 → 自行车/VMAS 执行轨迹
                                  ↓
意见条件下的邻车公共可执行动作 → 邻车预测轨迹
                                  ↓
覆盖圆扫掠净空 → 动作违反量 → Actor 优势惩罚 → PPO
```

与第四步的区别在于：不为本车搜索替代动作，只评价已经采集的动作。
所有共享策略车辆各自计算针对可见邻车的有向成本，不再只处理 A1。
邻车角速度由连续两帧局部航向观测估计；不可见、重生、跳变及跨终止边界时清除历史。
本车使用自身当前运动与控制状态，邻车不使用其私有控制、路线或未来动作。

对有效意见，沿用 `rho=(z+1)/2`。缺失或无效意见采用 `rho=0`。
邻车假设复用第四步的多圆 ORCA 目标和一个公共自行车控制；不可达、初始缓冲接触、
无需修正或零合作假设均回到原观测运动外推，不能把不可达目标当作已经满足。

## 2. 动作违反量和 Actor 更新

记当前采样动作为 `a_i`，邻车集合为 `N_i`。对本车执行轨迹与第 `j` 辆邻车的条件轨迹，
求全预测时域、全部覆盖圆对的扫掠净空下界 `d_lower_ij(a_i)`，单位为米。
它包含覆盖圆半径、固定缓冲及插值曲率误差项，与第四步检查一致。

定义本车最严重的违反量：

\[
v_i(a_i)=\max_{j\in\mathcal N_i}
\left[\epsilon-d^{lower}_{ij}(a_i)\right]_+,
\qquad \epsilon=0.005\ \mathrm m.
\]

没有可见邻车时取零。将它缩放并限幅为成本：

\[
c_i=\min\!\left(\frac{v_i}{s},c_{max}\right),
\qquad s=0.1\ \mathrm m,\quad c_{max}=1.
\]

原物理 DGPPO 处理后的 Actor 优势记为 `A_i^physical`。新增训练优势为：

\[
\widetilde A_i=A_i^{physical}-\lambda_k c_i.
\]

首轮配置中，`lambda_k=0.2*min(1,k/5)`，`k` 为实际进行 Actor 更新的采样批次序号。
Value 预热期间不计入这五批，新增权重取零。
PPO 仍使用原采样动作、旧动作对数概率和通常的裁剪目标：

\[
L^{actor}=-\mathbb E\left[
\min\left(r_i\widetilde A_i,
\operatorname{clip}(r_i,1-\eta,1+\eta)\widetilde A_i\right)\right].
\]

`r_i` 为新旧策略对原动作的概率比，`eta` 为 PPO 裁剪参数。
违反量只在每批有序轨迹采集后计算一次并分离梯度，在该批全部 PPO epoch 中固定。
梯度通过动作概率进入 Actor，不对几何搜索、NOD 或 Safety Value 反向传播。
额外成本降低风险动作的相对更新优势；若总优势仍为正，并不保证该动作概率必然下降。

这是采样动作的局部成本代理，不对它再计算 GAE，也不增加成本 Critic。
它不等同于求解严格的长期约束优化问题，尚不能声称提高实际通行性能。

## 3. 首轮保留和训练哪些部分

| 部分 | 本阶段设置 |
|---|---|
| Actor、意见消息聚合器 | 继续由 PPO 更新 |
| 任务 Critic | 原任务回报训练，目标不加入几何成本 |
| NOD 预测器和意见动力学 | 冻结，仍在线推理 |
| Safety Value | 保留原物理标签和独立训练 |
| 原物理 DGPPO | 保留，固定 alpha |
| 旧的意见调节 alpha | 新配置中关闭，隔离新机制 |
| 环境奖励、车辆尺寸及缓冲 | 沿用 CBF 分支：`cbf_vehicle`、多圆几何和固定缓冲 |
| 测试时动作修正器 | 训练不启用；测试可另行选择 |

条件邻车轨迹是假设，不是对真实邻车动作的控制或保证。
因此原物理 Safety 约束继续存在。本阶段没有扩大物理安全保证，也没有修改道路判定。

## 4. 执行训练

独立配置：`configs/current/action_envelope/01_control.json`。
从 CBF 奖励分支固定 alpha 的 `reward3.18` 初始化 Actor、任务 Critic、NOD、Safety Value：

```text
checkpoints/nod_cbf_vehicle/seed5080868027432654403/02_control_fixed_alpha/reward3.18
```

```bash
python main_training.py --method nod --config configs/current/action_envelope/01_control.json
```

该模型已经采用 `cbf_vehicle` 奖励，且固定 alpha，与本阶段关闭旧意见调节路径的设置一致。
配置保留该分支的 CBF 奖励系数、多圆几何、`grouped_mse`、0.5 秒观测风险下界，
以及有界渐增的物理 DGPPO 惩罚（权重 0.2、尺度 5、上限 1、渐增 10 批）。
不能仅替换权重路径而继续使用旧奖励和旧 Safety 设置；也不比较新旧奖励的绝对大小。

使用原训练种子 `5080868027432654403`，每批 4096 帧、32 环境，
共 30 批（包括 5 批 Value 预热），每批最多 30 个 PPO epoch；
Actor 学习率 `1e-5`，近似 KL 上限 `0.005`。这些是新的微调预算，不是从头训练。
几何预测 1 秒，插值步长不超过 0.02 秒，每次处理最多 128 个有向车辆对。
预测时域内重复施加当前采样控制指令，并不预测本车后续策略变化。

输出独立保存到：

```text
checkpoints/nod_cbf_action_envelope/seed5080868027432654403/01_control/
```

配置记录于 checkpoint 参数；Safety sidecar 还保存动作成本的训练契约。
普通恢复训练时本阶段的局部观测历史和五批权重渐增计数重新开始；
不要把跨进程恢复视为位级连续的原训练。

## 5. 最小验收与可视化

生成 checkpoint 后，先直接看 Actor 的表现：

```bash
python main_testing.py \
  --model-path checkpoints/nod_cbf_action_envelope/seed5080868027432654403/01_control/ \
  --scenario intersection_2 --env-seed 101 --no-speed-print
```

此命令没有启用动作修正器，可观察学习本身的效果。视频保存于新模型目录下：

```text
visualization/intersection_2/envseed101_rewardX.XX/video.mp4
```

`rewardX.XX` 是实际选择的 checkpoint 前缀。需要比较第四步的运行时修正器时，
另行附加 `--action-envelope --envelope-opinion`；该视频不能单独用于证明训练收益。

训练 JSON 的 `safety_value_metrics_list` 及 WandB 的 `safety_value/` 记录：

| 字段 | 说明 |
|---|---|
| `envelope_weight` | 当前实际惩罚权重；预热为零，之后渐增 |
| `envelope_advantage_changed_count` | 多少 Agent 样本受到新增惩罚 |
| `envelope_violation_rate/mean_m` | 当前采样动作的预测违反比例/平均米数 |
| `envelope_baseline_violation_mean_m` | 同批原观测运动外推下的违反量 |
| `envelope_opinion_violation_delta_m` | 意见假设改变了多少违反量 |
| `envelope_hypotheses_applied/unreachable` | 条件假设应用数/不可达数 |
| `envelope_penalized_log_prob_delta_mean` | 小批探针中受罚动作更新后的对数概率变化 |
| `envelope_compute_seconds` | 每批几何计算耗时 |

探针变化含任务、物理约束、熵及几何成本的共同作用，不能单独归因于新惩罚。
最终仍需与源模型在相同环境种子下比较实际碰撞、停滞与通行效率。
训练奖励仍是原环境奖励，不包含新增几何成本，不能只凭奖励高低判断本阶段成功。

回归检查：

```bash
python -m pytest tests/test_action_envelope.py tests/test_execution_envelope.py \
  tests/test_testing_action_envelope.py tests/test_opinion_envelope.py \
  tests/test_action_envelope_training.py -q
```

其中包含真实环境三步接口检查，不执行训练。
