# 第二步：车辆曲线可行域与最小动作修正

本步骤在[第一步](ACTION_ENVELOPE_STEP1.md)的固定状态诊断上，实现
“名义动作 → 车辆曲线 → 可行域 → 最小修正动作”的完整几何链路。
仍固定 `rho=0`，不依赖邻车主动提供额外避让，不读取未来路线或意图。
当前合成场景使用已知参考控制来规定邻车未来运动，所有净空结论都以这一预测
成立为前提。尚未接入训练、在线 Actor 或环境动作替换。

## 执行

```bash
python -m scripts.visualize_action_envelope --open
```

默认现在进入第二步，也可以显式指定 `--stage 2`。结果与第一步分目录保存：

```text
outputs/diagnostics/action_envelope_step2/
  action_envelope.html
  action_envelope_inline.html
  action_grid.csv
  summary.json
```

保留第一步入口：

```bash
python -m scripts.visualize_action_envelope --stage 1 --open
```

可使用 `--speed-count`、`--steering-count` 调整网格密度。名义动作的直接检查不受
网格密度影响；发生修正时，最优性仅针对所给网格，不代表连续空间的全局最优。

## 曲线决定动作可行性

直接复用第一步的精确恒定控制自行车解、多圆覆盖、连续时间插值误差界。
设全部邻车、覆盖圆对和时间段的净空下界最小值为 `d_lower(a)`，则

\[
\mathcal A_{\mathrm{feasible}}=
\{a=(v,\delta)\in\mathcal A_{\mathrm{bounds}}:\underline d(a)\ge0\},
\qquad G(a)=[-\underline d(a)]_+.
\]

`G` 的单位为米，表示几何违反量；第一步半平面残差 `g` 的单位为 `m/s`，两者
分开记录。曲线可行性使用严格的 `d_lower>=0`，不会通过容许一个小负净空来
把接触标成可行。动作上下限也必须同时满足。

默认 `v∈[0,1] m/s`、`delta∈[-35,35]°`。这些是控制幅值约束，不包含道路边界
和动作变化率约束。图中道路线用于提供场景参考。

半平面保留为对照信息，不再作为曲线可行域的额外门控条件。因此，第一步里
“曲线已有净空但被半平面拒绝”的动作可以进入本步骤的候选集；反过来，半平面
通过但曲线出现缓冲接触的动作会被排除。

## 最小修正

对于名义动作 `a_nom`，先检查它本身：若满足幅值和曲线约束，原样返回。
即使它不在网格节点上，也不会被量化或产生额外转角抖动。

需要修正时，对全部通过检查的网格节点求

\[
a^*=\arg\min_{a\in\mathcal G\cap\mathcal A_{\mathrm{feasible}}}
\left[\left(\frac{v-v_{\mathrm{nom}}}{s_v}\right)^2+
\left(\frac{\delta-\delta_{\mathrm{nom}}}{s_\delta}\right)^2\right].
\]

`s_v=max(|v_min|,|v_max|)`，`s_delta=max(|delta_min|,|delta_max|)`，默认分别为
`1 m/s` 和 `35°`。归一化避免直接把速度与弧度的平方相加。代码遍历全部可行节点，
所以找到的是该网格上此目标的最小值；同值时按网格原始索引确定选择。
代价计算和轨迹检查分别分块，限制临时张量的内存占用。

返回状态有三种：

| 状态 | 含义 | 动作 |
|---|---|---|
| `kept` | 名义动作本身通过 | 原名义动作 |
| `projected` | 名义动作未通过，网格内找到替代 | 最小代价的可行节点 |
| `no_feasible` | 网格内没有获得净空证明的动作 | `None` |

`no_feasible` 不表示已经证明连续可行集为空。原因还会区分
`initial_buffer_contact` 与 `grid_has_no_certified_action`。当前缓冲接触包含在
检查时间区间中，因此不能用未来恢复来倒推当前安全。失败时没有自动停车或
“最小风险动作”的隐式输出，调用方必须处理这一状态。

## 接口

实现位于 `utilities/nod_marl/action_envelope.py`：

```python
domain = build_trajectory_action_set(
    ego_state, neighbor_states, neighbor_reference_actions,
    candidate_actions, geometry,
    action_low=action_low, action_high=action_high,
    l_f=l_f, l_r=l_r, horizon=1.0, substep=0.02,
)
result = domain.project(nominal_action)

# result.status: kept / projected / no_feasible
# result.action: (speed, steering) tensor or None
# result.clearance_lower: adopted action's buffered clearance lower bound
# result.cost: normalized squared action correction, or None on failure
```

场景状态、邻车参考控制与网格在构建时保存快照。`domain.signed_constraint(a)` 与
`domain.violation(a)` 允许计算任意候选动作的几何约束，并保留动作梯度；离散
最近节点选择本身不可微。`domain.grid_projection_indices(actions)` 用于批量查询
到已验证网格的最近节点，没有节点时返回 `-1`。

## 可视化与记录

点击动作网格或调整滑块设置名义动作：

- 绿色背景表示满足曲线与幅值约束，红色表示未通过检查。
- 菱形是名义动作，十字是采用的动作，连线显示修正方向；失败时没有十字。
- 道路图用橙色虚线表示名义轨迹，蓝色实线表示采用轨迹。预览时间滑块能查看
  两者的车身位置及与邻车的关系。
- 半平面边界作为细虚线保留，用于查看两种判定的差异。

`summary.json` 保存六个预选动作的前后结果、修正代价、原因及可行节点数。
`action_grid.csv` 对每个网格动作保存 `curve_violation_m`、`curve_feasible`、
`projection_status`、替代动作、替代净空与修正代价，同时保留第一步的半平面列。
其中 `combined_pass` 是历史对照列，表示半平面与曲线均通过，不是第二步的
最终可行条件；最终条件是 `curve_feasible`。

默认网格下，六个预选例应依次为：

| 场景 | 预期状态 |
|---|---|
| 相邻车道会车 | `kept` |
| 同车道迎面接近 | `projected` |
| 转向侵入邻道 | `projected` |
| 邻车已驶离冲突区 | `kept` |
| 弯道车头扫掠 | `projected` |
| 初始已进入缓冲接触 | `no_feasible`，动作 `None` |

这些是合成固定状态的验收例，不是闭环策略评估。获净空证明只覆盖给定预瞄区间，
依赖双方保持给定控制和自行车模型成立，不代表后续时刻、模型误差或道路约束下的
安全保证。迎面案例的替代动作可能离开示意车道，当前不把它称为道路可行动作。

[第三步](ACTION_ENVELOPE_STEP3.md)已增加 `main_testing.py` 的可选 A1 动作修正，
将合成场景的已知邻车控制替换为可观测运动外推，并显式处理恢复制动。

检查命令：

```bash
python -m pytest tests/test_action_envelope.py -q
```

在第一步几何回归上增加了：网格外名义动作原样保留、网格最小修正代价、迎面案例
释放候选、扫掠动作拒绝、幅值过滤、多名义动作分块查询、空网格、失败无动作、
极小负净空拒绝以及导出数据一致性。
