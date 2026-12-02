# 动作违反量控制与旁路 Safety Value

本次把 Actor 的额外安全引导统一为动作几何违反量，避免未来状态 Value 与短时动作几何同时改变同一份 Actor 优势。Safety Value 继续独立训练和保存，但不参与控制更新。本配置用于检验这项简化是否有效，尚无性能改善结论。

第 1—4 节记录 `02_shadow_value_control` 的加法成本版本。第 5 节为后续优化：
`03_geometric_gate_control`，新增几何正任务优势门控，其余网络和训练预算相同。

## 1. 当前链路

```text
CBF 环境奖励 → 任务 Critic / GAE ───────────────────┐
                                                  ↓
局部历史 → 冻结 NOD → 意见条件邻车预测 → 动作违反量 → PPO Actor
                  └→ 意见消息聚合器 ───────────────→ Actor 输入

独立轨迹 → 原物理风险标签 → Safety Value 拟合与记录
                           （不返回 Actor 更新链路）
```

CBF 奖励、NOD 输入及其冻结状态、意见条件邻车假设、自行车/VMAS 执行模型、扫掠净空计算均沿用上一配置。任务 Critic 和意见消息聚合器继续由 PPO 更新，NOD 预测器与意见动力学不更新。这里没有额外训练一个 PPO 意见门控网络。

记环境 CBF 奖励产生的任务 GAE 为 `A_task`，按原 `current` PPO 配置在时间维度上标准化，得到 `A_norm`。对本车已采样动作计算：

\[
v_i=\max_{j\in\mathcal N_i}[0.005-d^{lower}_{ij}]_+,
\qquad c_i=\min(v_i/0.1,1),
\]

其中距离单位为米，无可见邻车时取零。新 Actor 优势为：

\[
\widetilde A_i=A_i^{norm}-\lambda_k c_i,
\qquad\lambda_k=0.2\min(1,k/5).
\]

`k` 为实际进行 Actor 更新的采样批次序号，从第一批开始计数。该批成本分离梯度，在全部 PPO epoch 中固定。PPO 使用原采样动作、旧动作概率和原任务 Value target；不重新标准化混合后的优势，不把几何成本写入环境奖励或任务 Critic 目标。

Safety Value 保留原多圆物理风险标签、DGPPO target、`grouped_mse` 和 0.5 秒观测风险下界。此处 `safety_control_mode=dgppo` 仅保留 Value 模型/标签与任务优势标准化的既有实现；`is_using_safety_constraint=false`、`dgppo_weight=0` 明确关闭其控制作用。Actor 优势准备阶段不调用 Safety Value 的状态构造或前向预测；Value 拟合数量不影响 Actor 是否更新、学习率进度和周期 checkpoint 编号。

这仍是软惩罚。任务优势足够大时，违反动作的总优势仍可能为正；意见条件预测也不保证邻车实际采取所假设的让行动作。因此不能据此宣称无碰撞或永久可行。

## 2. 对照设置

| 项目 | 上一配置 `01_control` | 新配置 `02_shadow_value_control` |
|---|---|---|
| 初始化 | CBF 固定 alpha 分支 `reward3.18` | 相同 |
| CBF 奖励、NOD、动作成本参数 | 原设置 | 相同 |
| Safety Value 拟合 | 开启 | 开启 |
| Value 对 Actor 的门控与惩罚 | 开启 | 关闭 |
| Value 预热 | 5 批，冻结 Actor | 无，第一批即可更新 Actor |
| 总采样批次 | 30 | 25 |
| 可更新 Actor 的批次 | 25 | 25 |

两者保持最多 25 批 Actor 更新预算，每批 4096 帧、最多 30 个 PPO epoch，学习率 `1e-5`，近似 KL 阈值 `0.005`。新配置省去 5 批仅用于 Value 预热的采样；两次训练的逐批轨迹、随机数消耗及 Value 拟合总量不相同，不构成位级重放。

不使用上一实验训练出的 `reward3.13` 继续微调，避免把累计训练量混入这次比较。随机种子仍为 `5080868027432654403`。

## 3. 执行命令

在项目根目录执行：

```bash
python main_training.py --method nod \
  --config configs/current/action_envelope/02_shadow_value_control.json
```

输出独立保存到：

```text
checkpoints/nod_cbf_action_envelope/seed5080868027432654403/02_shadow_value_control/
```

训练完成后直接可视化 Actor：

```bash
python main_testing.py \
  --model-path checkpoints/nod_cbf_action_envelope/seed5080868027432654403/02_shadow_value_control/ \
  --scenario intersection_2 --env-seed 101 --no-speed-print
```

视频位于上述模型目录的 `visualization/intersection_2/envseed101_rewardX.XX/video.mp4`。本命令不启用运行时动作修正器，可与源模型及 `01_control` 在同一场景/种子下比较。

## 4. 直接检查的训练记录

`safety_value_metrics_list` 中应出现：

- `shadow_only=1`，`barrier_enabled=barrier_active=barrier_weight=0`：物理 Value 没有修改 Actor 优势。
- `finetune_actor_frozen=0`，`finetune_ppo_updates>0`：第一批即可进行 PPO 更新。
- `optimizer_updates>0`：Safety Value 仍在独立拟合；它的 `actor_updates=0` 不表示 PPO 未训练。
- `envelope_weight` 从 `0.04` 渐增至 `0.2`；有风险采样动作时 `envelope_advantage_changed_count>0`。
- `envelope_violation_rate`、`envelope_penalized_log_prob_delta_mean` 记录预测违反与采样动作概率变化。概率变化也含任务与熵的影响，不能单独归因于成本。

最终以同场景/种子的车车碰撞、停滞与通行表现确认性能。回归测试覆盖 Value 不被 Actor 链路读取、预热隔离、几何成本的 Actor 梯度，以及独立 Value 参数仍可更新；不替代性能测试。

```bash
python -m pytest tests/test_action_envelope_training.py tests/test_safety_finetune.py -q
```

## 5. 优化：对预测会进入违反区域的动作撤销正任务优势

加法成本无法阻止高回报风险动作获得正优势。例如任务优势为 `+2`、成本为 `1`、权重为 `0.2` 时，原总优势仍为 `+1.8`。本次保留原成本尺度，在满足几何条件的样本上撤销正任务优势，不增加网络、预测头或训练阶段。

对每个可见车辆对，令 `d0_ij` 为**当前姿态下覆盖圆净空减固定缓冲**，`d_lower_ij` 为原执行模型计算的预测扫掠净空下界。两者使用相同车辆尺寸与缓冲，单位为米。定义：

\[
G_i=\mathbb I\left\{\exists j\in\mathcal N_i:
d^0_{ij}>\epsilon\ \land\ d^{lower}_{ij}<\epsilon\right\},
\qquad\epsilon=0.005\ \mathrm m.
\]

`G_i=1` 表示至少有一对车辆当前仍有净空，但本次采样动作的条件预测会进入违反区域。
当前已在违反区域内的车辆对不会单独触发门控，以保留脱离接触的任务信号；若还存在另一对符合条件的车辆，门控仍可触发。
这项判断没有搜索全部备选动作，不能称为“可避免碰撞”的证明或“存在安全替代动作”的证书。

记 `A_i` 为原标准化任务优势，`[A_i]_+=max(A_i,0)`，`c_i` 为前述限幅动作成本，
`r_k=min(1,k/5)` 为实际 Actor 更新批次的渐增系数。新版优势为：

\[
\widetilde A_i=A_i-r_kG_i[A_i]_+-r_k\,0.2\,c_i.
\]

没有预测违反时 `c_i=G_i=0`，优势完全不变。门控只撤销正任务优势，不把负任务优势改为零。
第 5 批起 `r_k=1`，对门控样本有：

\[
\widetilde A_i=\min(A_i,0)-0.2c_i<0.
\]

因此，门控充分启用时，这类违反动作不再因较高任务回报而获得正的 PPO 优势。
显式几何成本仍限制为 `0.2`；总优势变化还包含正任务优势的撤销量，不能将总变化也描述为最多 `0.2`。
预热渐增期间仍可能出现正总优势，这属于渐进启用的设计。

| 示例（完全启用） | 任务优势 | 成本 | 门控 | 新优势 |
|---|---:|---:|---:|---:|
| 安全动作 | +2 | 0 | 0 | +2 |
| 预测从有净空进入违反 | +2 | 1 | 1 | −0.2 |
| 同类违反且任务本已不利 | −1 | 1 | 1 | −1.2 |
| 只有既有接触、未触发新进入门控 | +2 | 1 | 0 | +1.8 |

这些是优势层面的性质。共享 Actor 参数、其他样本、熵正则和多轮 PPO 更新仍会共同影响实际动作概率。
它不保证每次更新都降低每个风险动作的概率，不保证无碰撞；当前成本仍只覆盖车车几何，没有新增道路成本。
当前接触样本仍保留原加法成本，并非完全免罚。

### 配置、训练与可视化

新参数 `action_envelope_task_mode` 默认为 `additive`，历史配置继续使用原加法行为；
新版设为 `gated`，并要求物理 Value 对 Actor 的控制关闭，以避免两层门控叠加。

新配置与 `02` 相比只改变该模式和输出目录。它同样从 CBF 分支 `reward3.18` 初始化，
使用相同种子、25 批预算和 5 批渐增，不从本次训练出的 `reward3.17` 继续训练。

```bash
python main_training.py --method nod \
  --config configs/current/action_envelope/03_geometric_gate_control.json
```

训练完成后：

```bash
python main_testing.py \
  --model-path checkpoints/nod_cbf_action_envelope/seed5080868027432654403/03_geometric_gate_control/ \
  --scenario intersection_2 --env-seed 101 --no-speed-print
```

模型和视频保存到新目录 `checkpoints/nod_cbf_action_envelope/seed5080868027432654403/03_geometric_gate_control/`。

新增日志用于区分“公式已接通”和“实际更新有效”：

| 字段 | 含义 |
|---|---|
| `envelope_gate_strength` | 门控系数，第 1—5 批为 0.2、0.4、0.6、0.8、1 |
| `envelope_gate_count` | 满足几何门控条件的样本数，不表示已证明存在安全备选动作 |
| `envelope_task_suppression_mean` | 撤销正任务优势的全样本平均量 |
| `envelope_gated_positive_advantage_before_rate/after_rate` | 门控样本中原/新优势为正的比例；完全启用后后者应为零，同时需检查门控样本数大于零 |
| `envelope_violating_positive_advantage_before_rate/after_rate` | 所有预测违反样本中的正优势比例，包含保留恢复信号的既有接触样本 |
| `envelope_initial_violation_pairs` | 当前已在违反区域内的有向车辆对数 |
| `envelope_advantage_delta_abs` | 成本和门控合计造成的优势绝对改变量 |
| `envelope_gated_probe_count/log_prob_delta_mean` | 小批探针中的门控样本数及实际对数概率变化，需结合样本数解读 |

Safety sidecar 的动作训练契约额外记录门控规则；物理 Value 网络契约、目标和损失不变。
成本、门控及缓存意见均分离梯度。模型不启用运行时动作替换，性能仍由实际视频及评估结果判定。

## 预测与实际执行对照诊断

`03` 的几何门控已经接通，但单次测试未表现出优于 `02` 的收益。下一步先定位几何预测与真实执行的偏差，
不增加网络、不重新训练，也不改变现有动作或优势。诊断实现为测试结束后的独立分析：

```bash
python main_testing.py \
  --model-path checkpoints/nod_cbf_action_envelope/seed5080868027432654403/03_geometric_gate_control/ \
  --scenario intersection_2 --env-seed 101 \
  --audit-envelopes --no-speed-print --no-realtime
```

默认时域为 1 秒，分别统计 0.05、0.25、0.5、1 秒的预测；若修改 `--envelope-horizon`，必须是环境时间步的整数倍。
不加 `--action-envelope`：该开关会替换 A1 的动作，而本次诊断需要保留模型原始动作。
采集时仅额外保存本车执行状态和具体车辆对的物理接触标记，不调用额外的 Actor/NOD 推理。
诊断期间可能需要额外计算时间，但不影响已经采集的轨迹。

当前模型的输出目录为：

```text
checkpoints/nod_cbf_action_envelope/seed5080868027432654403/03_geometric_gate_control/
  visualization/intersection_2/envseed101_reward3.27/prediction_audit_v1/
```

`reward3.27` 由该目录内最高奖励的有效 checkpoint 决定；将来新增模型后名称可能变化。
`prediction_audit_v1` 独立于原视频目录，保留原来的测试结果。

| 文件 | 用途 |
|---|---|
| `video.mp4`、`agent_speeds.csv`、`test_setup.json` | 本次测试的视频、速度和配置 |
| `prediction_audit.html` | 本地打开即可，按实际接触事件选择观察方与预测提前量；拖动时间查看预测和实际车身位置 |
| `prediction_pairs.csv` | 所有可见有向车辆对在各时域的间隙、接触、有效性和终点误差 |
| `prediction_summary.json` | 各时域完整/截断数量、误差均值和预测通过后实际接触的窗口数 |
| `prediction_events.json` | 无向车车接触事件，以及两侧车辆在接触前的预测和实际轨迹 |
| `audit_inputs.pth` | 紧凑测试数据，可重新分析，无需再次运行环境 |

只需数据时可以加 `--no-video`。重新分析已有数据：

```bash
python -m scripts.analyze_envelope_predictions \
  --input checkpoints/nod_cbf_action_envelope/seed5080868027432654403/03_geometric_gate_control/visualization/intersection_2/envseed101_reward3.27/prediction_audit_v1/audit_inputs.pth
```

### 如何解释结果

预测复用训练成本的自行车执行模型、局部可见关系、意见身份对齐和条件邻车求解器。
输入仅为决策前缓存的状态、历史和本次实际动作；未来状态、未来可见性和接触记录仅用于事后对照。

1. **本车固定动作预测误差**：当前动作保持不变的预测，与真实策略每步重新决策后的轨迹比较。
   一步误差应接近数值误差；长时域误差增大可能来自后续重新规划，不能直接归因于自行车模型错误。
2. **邻车观测运动外推误差**：由当前局部线速度和连续两帧估计的角速度外推。第一帧或历史中断时角速度回退为零，并在 CSV 标记历史不可用。
3. **邻车意见条件预测误差**：在同一个本车候选动作下加入意见对应的条件让行假设。
   重点比较 `hypothesis_applied=True` 样本的条件误差减去观测外推误差；正值表示这项假设使终点预测更差。
   无有效意见时 `rho=0`，精确退回观测外推；条件求解失败时同样回退并保留原因。
4. **实际接触对齐**：从实际发生的某一车辆对接触向前回看四种时域，分别展示两侧车辆当时的预测。
   预测通过但随后接触表示实际执行偏离了预测所描述的条件，不应直接称为几何下界公式错误。
   反之，预测违规而实际安全也不能称为误判，因为后续动作可能已避开了原来的固定动作风险。

实际间隙用与训练一致的多圆覆盖减去缓冲，在环境时间步采样；物理接触来自原有矩形车身碰撞检测。
两者不是同一个判据，实际采样间隙不构成连续时间保证。道路接触单独计数，不扩展本次车车预测模型。

车辆重生、代次变化、位置跳变、环境重置或记录结束会截断未来窗口。截断窗口不进入完整时域终点误差和比例；
有效前缀内已经发生的接触仍保留。接触事件按无向车辆对去重；预测窗口按有向对统计且在时间上重叠，不能当作独立实验重复。
完整 rollout 的最后一个 transition 可能没有对应的视频回调帧，因此事件按决策索引和 `dt` 定时，视频末尾可能少一帧。
