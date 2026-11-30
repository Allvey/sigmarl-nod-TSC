# 关闭 NOD/Safety 的 SigmaRL 1.6.0 奖励对照

本实验先检查基础 PPO 在对齐奖励后能否学习有效通行。仅对齐官方
SigmaRL **1.6.0 默认 `rew_method="distance"`** 的奖励函数，保留本项目
PPO 网络、观测、运动学执行与重置流程，不宣称完整复现 SigmaRL 1.6.0。
官方源码：

- [Parameters](https://github.com/bassamlab/SigmaRL/blob/1.6.0/sigmarl/helper_common.py)
- [reward / TTC branches](https://github.com/bassamlab/SigmaRL/blob/1.6.0/sigmarl/scenarios/road_traffic.py)

## 奖励定义

训练阶段：

```text
r = clip(r_progress - 0.2*near_road - 0.2*sum_j(near_agent_j), -1, 1)
near_road = clip(1 - boundary_clearance/0.02, 0, 1)
near_agent_j = clip(1 - center_distance_j/0.3, 0, 1)
```

沿参考路径前进项与官方相同，系数为 0.1；排除自身邻接项。保持官方
`distance` 分支对邻车风险求和的方式，不加按邻车数平均。
不加入速度、时间、中心线偏差、转向变化、预测净空惩罚。
官方默认 `distance` 训练分支不单独累加实际碰撞的 -1 项，本配置也严格遵循；
碰撞统计、碰撞终止/重置仍保留。这不同于 `distance_sparse`，也不同于 TTC 分支。

与官方一致，测试模式保留前进项，改为累加到达出口 +1、车车碰撞 -1、
道路碰撞 -1，不再加入近车/近边界塑形。训练与测试奖励不能直接比较。

## 实验设置与执行

配置：`configs/current/ppo_sigmarl160_distance.json`。
4 车、CPM 交叉口、种子 `5080868027432654403`、250 轮、每批 4096 帧、
每批 PPO 优化 60 轮；这些训练设置沿用本项目，不是官方 1.6.0 的全套配置。
关闭 NOD、消息输入、Safety Value、Safety Critic、安全约束、优先级、Deadlock
与新增控制限幅/连续性损失，不读取已有权重。

```bash
python main_training.py --method ppo --config configs/current/ppo_sigmarl160_distance.json
```

模型与训练曲线独立保存到：

```text
checkpoints/ppo_sigmarl160_distance/seed5080868027432654403/
```

训练完成后，先可视化先前表现较差的场景：

```bash
python main_testing.py --method ppo --scenario intersection_3 --env-seed 101 --no-speed-print
```

`intersection_3` 按场景定义使用 8 车，属于从 4 车训练到 8 车测试。也可同时
检查原 CPM 子场景及新地图：

```bash
python main_testing.py --method ppo --scenarios intersection_1 intersection_2 intersection_3 --env-seed 101 --no-speed-print
```

视频和速度日志在新模型目录下的 `visualization/<scenario>/envseed101_<reward前缀>/`。
根据碰撞、通行和震荡表现判断基础策略质量；默认距离惩罚仍可能惩罚安全相邻会车。
之后才叠加 NOD/Safety。固定的三方法评估模型、已有配置及其默认奖励均保留。

针对性检查（不启动训练）：

```bash
python -m pytest tests/test_sigmarl160_reward.py -q
```

## 独立对照：用运动相关 CBF 违规替换近车距离惩罚

配置：`configs/current/ppo_cbf_vehicle.json`，奖励名称 `cbf_vehicle`。
这是受 1.6.0 CBF 思路启发的本地运动版本，**不是其 TTCBF/QP 分支的完整复现**。
保留上面距离分支的前进项、近道路边界项、测试模式奖励，以及原有碰撞判定与重置。
只将训练时的近车距离求和项改成有界的最严重 CBF 违规项，不叠加两种近车惩罚：

\[
r_i=\operatorname{clip}\bigl(r_{\rm progress}
-0.2\,\mathrm{near\_road}-w_v\,v_i,-1,1\bigr).
\]

### 车身几何与运动信息

每辆车按纵向分成 3 个小矩形，每段用外接圆覆盖；采用实际车长、车宽。
设圆半径为 \(r\)，车体位置、朝向、速度、角速度为 \(x_i,\theta_i,v_i,\omega_i\)，
第 \(k\) 个圆相对车体中心的世界坐标偏移为 \(o_{ik}\)，则

\[
c_{ik}=x_i+o_{ik},\qquad
\dot c_{ik}=v_i+\omega_i J o_{ik},\qquad
J=\begin{bmatrix}0&-1\\1&0\end{bmatrix}.
\]

使用仿真一步执行后的实际速度和角速度，包含执行器与 VMAS 阻力的结果。
奖励因当前动作造成的实际运动而变化；不读取邻车预定动作、未来加速度、参考路线，
也不把期望速度直接视为实际执行速度。训练奖励遍历场景中的其他车辆；
Actor 的局部观测与原配置相同，并未扩展可观测邻车数量。

### CBF 违规与安全会车排除

对每个车身覆盖圆对定义 \(p=c_{jl}-c_{ik}\)、\(u=\dot c_{jl}-\dot c_{ik}\)：

\[
h=\|p\|^2-(2r+d_b)^2,\qquad
m=2p^\top u+\alpha h.
\]

这里 \(h\ge0\) 是圆对净空充足，\(m\ge0\) 是一阶 CBF 条件。
使用当前圆心速度作短时线性外推：

\[
t^*=\operatorname{clip}\left(-\frac{p^\top u}{\|u\|^2},0,T\right),\qquad
g=\operatorname{clip}\left(\frac{2r+d_b-\|p+t^*u\|}{\max(d_b,\varepsilon)},0,1\right).
\]

零相对速度时取 \(t^*=0\)，\(\varepsilon=10^{-6}\,\mathrm m\)。相关性权重
在缓冲区外为 0，进入缓冲区后连续增加，圆相接触时为 1，避免二值掩码在临界处跳变：

\[
v_i=\max_{j\ne i,k,l}
g_{ik,jl}\,\operatorname{clip}(-m_{ik,jl}/m_{\rm nom},0,1).
\]

这样，同样距离的接近、驶离和停止状态可得到不同惩罚；横向净空足够的相邻车道
会车不会仅因距离减小受罚。取最严重项，车辆数增多不会直接造成惩罚线性累积。
归一化尺度固定，避免当前其他车辆改变同一违规量的惩罚尺度。

| 配置字段 | 初值 | 意义 |
|---|---:|---|
| `vehicle_circle_count` | 3 | 每车覆盖圆数量 |
| `vehicle_clearance_buffer` | 0.02 m | 圆覆盖之外的净空缓冲 |
| `cbf_reward_alpha` | 5 s⁻¹ | 安全余量允许下降的速率；安全侧越大越宽松 |
| `cbf_reward_normalizer` | 0.2 m²/s | CBF 违规的固定归一化尺度 |
| `cbf_reward_lookahead` | 1 s | 净空相关性权重的预测时域 |
| `cbf_reward_vehicle_weight` | 0.2 | 最严重近车违规的最大惩罚幅值 |

在安全侧，增大 \(\alpha\) 会放宽条件；越界后其作用不同，不能笼统理解为全局惩罚权重。
这只是奖励塑形：没有 QP 动作修正或逐步强制约束，且相关性掩码与线性预测均为近似，
不构成无碰撞保证。该修改没有添加转向/速度平滑损失，因此震荡是否改善要由实际测试确认。

### 训练与可视化

保持距离基线的种子、4 车、250 轮、PPO 超参数、网络、观测和控制执行相同。
仍关闭 NOD、Safety Value、Safety Critic、优先级、控制限幅与连续性损失，从头训练：

```bash
python main_training.py --method ppo --config configs/current/ppo_cbf_vehicle.json
```

独立输出，不覆盖距离基线：

```text
checkpoints/ppo_cbf_vehicle/seed5080868027432654403/
```

训练后，在同一个环境种子上测试：

```bash
python main_testing.py --method ppo \
  --model-path checkpoints/ppo_cbf_vehicle/seed5080868027432654403/ \
  --scenario intersection_3 --env-seed 101 --no-speed-print
```

视频在该模型目录的 `visualization/intersection_3/envseed101_<reward前缀>/video.mp4`。
不指定 `--model-path` 时，`--method ppo` 仍使用原来的距离奖励模型。
先比较车车碰撞、通行速度与速度/转向震荡；这两种奖励的训练回报数值不能直接排名。
性能确认后再决定是否叠加 NOD/Safety，不在本轮同时修改这些机制。

针对性检查（不启动训练或视频测试）：

```bash
python -m pytest tests/test_cbf_vehicle_reward.py tests/test_sigmarl160_reward.py -q
```
