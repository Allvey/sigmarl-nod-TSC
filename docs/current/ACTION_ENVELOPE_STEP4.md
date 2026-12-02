# 第四步：意见条件下的邻车预测与动作可行域

本阶段接入已有 NOD 意见，不新增网络、不训练、不改变 v3 的执行模型与风险恢复规则。
第一项验收是：相同交通状态、相同 Actor 原动作，仅改变意见对应的合作假设，是否产生不同的可行动作。
第二项验收是：在线缓存的意见是否能够沿相同链路影响 A1 动作。

## 1. 接入位置与语义

链路为：

```text
已有 NOD 的预动作 z（身份、代次、交互有效性检查）
  → 合作假设 rho
  → 一个邻车可执行动作（所有覆盖圆共用）
  → 邻车离散自行车预测轨迹
  → 本车候选动作逐个进行扫掠净空检查
  → 保持原动作 / 选择修正动作 / 回退 v3
```

有效缓存使用 `rho=(z+1)/2`；缺失、未就绪、交互无效、邻车重排不匹配、
重生代次不匹配、重复 ID 或非有限意见均不能获得合作假设。
无效边使用 `rho=0`，不从 `z=0` 猜测合作。

这里 `z=-1` 对应 `rho=0`，中性 `z=0` 对应 `rho=0.5`。
`rho` 是本次诊断采用的“邻车法向速度修正比例假设”，不是校准概率、物理距离，
也不是已有未来预测头中同名输出的直接复用。没有修改 NOD 的训练与演化方程。

## 2. 如何结合车辆动力学

对于本车覆盖圆 a 与邻车覆盖圆 b，用本车原动作经过实际离散执行模型得到的
下一步运动作为固定参考；邻车参考为当前观察到的运动。
调用已有 ORCA 几何投影，得到法向量 n_ab 与相对速度修正 u_ab，并定义

\[
\gamma_{ab}=n_{ab}^{\mathsf T}u_{ab}.
\]

仅 `gamma_ab > 0` 的圆对需要邻车提供修正。给每辆邻车寻找一个公共动作
`c_j=(速度指令, 转角指令)`，而不是给每个圆独立选择一个虚构速度。
记 `F_j(c_j)` 为下一步的 VMAS 执行运动（含自行车模型、阻力、限速与已启用的速率限制），
`V_jb^obs` 为观察到的圆速度，`V_jb^+(c_j)` 为由 `F_j(c_j)` 得到的圆速度：

\[
n_{ab}^{\mathsf T}\left[V_{jb}^{obs}-V_{jb}^{+}(c_j)\right]
\geq \rho_{ij}\gamma_{ab},\qquad \gamma_{ab}>0.
\]

从有限候选集中，在所有这些不等式同时满足的动作里，选下一步运动变化最小的动作：

\[
c_j^*=\arg\min_{c_j}
\left\|D^{-1}\big(F_j(c_j)-\dot x_j^{obs}\big)\right\|^2.
\]

`dot x_j^obs=(vx,vy,omega)`；`D` 的对角元素为 `(v_max,v_max,v_max/L)`，`L=l_f+l_r`。
邻车候选采用 21 个速度节点、25 个转角节点，并额外包含推断的原转角。
修正转角限制在推断原转角的 ±12° 内，同时服从物理转角限幅。
速度方向与观察的纵向运动一致，下一步实际运动也须同向。

邻车转角状态只由观察到的曲率近似推断：

\[
\hat\delta_j=\operatorname{clip}\!\left(
\arctan\frac{L\omega_j}{v_{j,\parallel}},\,-\delta_{max},\delta_{max}\right).
\]

纵向速度近零时取零。它是预测假设的一部分，未读取邻车私有控制状态、路线或 Actor 动作。
使用与本车相同的已知车辆参数，当前适用于本项目的同构车辆。

找到动作后，用同一个离散执行器在整个预测时域内保持该动作，生成所有覆盖圆的轨迹。
ORCA 不等式只负责选择邻车假设，最终本车可行性仍由完整轨迹扫掠决定。
邻车假设在本次求解中固定，不随本车候选动作重新选择，以免每个动作都获得不同的有利解释。

下列情况保持原来的常体坐标速度/角速度外推：

- `rho=0`，或没有需要修正的圆对；
- 已经发生缓冲区接触；
- 公共动作无法同时满足全部活跃圆对的目标。

目标不可达时，不把未达到的目标冒充为已经实现的合作。
多圆 ORCA 目标可能相互冲突，因此“不可达”是有效的诊断结果，不证明真实交通中不能避让。

## 3. 可行性检查和回退

本车每个候选动作、邻车每条预测轨迹均复用离散执行与分段插值模型。
圆心之间的线段最短距离减去曲率误差上界 `(M_ego+M_neighbor)*h²/8`，
再减去两圆半径与固定缓冲，得到净空下界 `d_lower`。
对条件自行车轨迹，平移部分在各插值段内为线性，覆盖圆的曲率上界为 `|offset|*omega²`。

通过仍要求 `d_lower >= 0.005 m`、动作限幅、实际运动方向检查，以及原有的下一步道路检查。
没有缩小车辆或安全缓冲。采样网格不能证明连续动作空间中不存在可行动作。

始终额外求解原来不假设新增让行的 v3 结果，并计算最终采用动作在原邻车外推下的净空。
若条件预测没有得到严格通过的候选，就执行原 v3 结果；不基于乐观预测重新设计恢复策略。
不启用新选项时完全沿用原先路径。

## 4. 如何可视化验收

先运行固定状态诊断，不需要模型或仿真：

```bash
python -m scripts.visualize_opinion_envelope --open
```

输出：

```text
outputs/diagnostics/action_envelope_step4/opinion_envelope.html
outputs/diagnostics/action_envelope_step4/opinion_envelope.json
```

网页并排显示 `rho=0 / 0.5 / 1`：同一交通状态、相同原动作、相同车辆比例。
时间滑块展示采用轨迹和两种邻车预测；鼠标移到速度—转角网格上，可查看两种净空。
四个固定状态分别为：可实现合作的路口交叉、相邻车道会车、合作目标不可达、邻车已驶离。
动作网格仅检查车车净空与下一步运动方向；不包含具体道路边界。

颜色约定：

| 颜色 | 含义 |
|---|---|
| 蓝色 | 原运动外推下也通过 |
| 青色 | 仅假设邻车执行所求合作动作时通过 |
| 浅红色网格 | 在当前预测下不通过 |
| 红色采用轨迹 | 未获净空证明的原 v3 恢复动作 |
| 灰虚线 | 邻车保持原运动 |
| 紫色 | 假设的邻车轨迹 |
| 橙虚线/点 | 本车原动作轨迹/原动作节点 |

固定路口示例中，原动作是 `(0.50 m/s,0°)`。
`rho=0` 需要修正；`rho=1` 下原动作可以条件通过。
这些是人为固定状态下的机制检查，不是模型性能提升或实际邻车让行的证据。

随后使用已有模型检查在线意见：

```bash
python main_testing.py --scenario intersection_2 --env-seed 101 \
  --action-envelope --envelope-opinion --no-speed-print
```

保持原 v3 对照：

```bash
python main_testing.py --scenario intersection_2 --env-seed 101 \
  --action-envelope --no-speed-print
```

也可强制一个固定假设，用于定位缓存问题：

```bash
python main_testing.py --scenario intersection_2 --env-seed 101 \
  --action-envelope --envelope-rho 0.5 --no-speed-print
```

在线版输出到原测试目录下的 `action_envelope_opinion_v1/online/`；
固定假设版输出到 `action_envelope_opinion_v1/rho0p5/` 等目录；原 v3 仍使用 `action_envelope_a1_v3/`。
完整视频位于对应子目录的 `video.mp4`，并附决策日志、实际后继状态、汇总与设置。

CSV 新增 `cooperation_neighbors`（请求比例、实际达到比例、可执行动作、有效性、原因）、
`baseline_status/command`、`baseline_adopted_clearance_m`、`conditional_fallback`。
`model_certified` 仍指在原邻车外推模型下通过；`conditional_model_certified` 指当前假设下通过。
`conditional_kept/projected` 单独计数，`uncertified` 仍包含这些没有原外推证明的步骤。

## 5. 本阶段能说明什么

这一实现说明意见可以通过可执行邻车预测改变本车可行动作与修正代价。
不保证邻车真的采用求出的动作，也不控制它们。条件轨迹的净空不等于实际交通安全保证。
也不保证较高 rho 总能扩大可行域：非线性转向、候选离散化和目标不可达都可能破坏嵌套性。

当前仅改变 A1，其他车辆维持原策略；并未增加所有车辆的联合调度。
道路检查范围及 v3 风险恢复局限保持不变。
不需要重新训练，性能确认交给相同场景下的视频与实际接触日志。

回归命令：

```bash
python -m pytest tests/test_action_envelope.py tests/test_execution_envelope.py \
  tests/test_testing_action_envelope.py tests/test_opinion_envelope.py -q
```
