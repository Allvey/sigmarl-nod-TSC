# 车身几何风险与连续控制

针对 `intersection_3` 中正常会车仍触发避让、速度与转向反复变化的问题。本分支是待训练候选，独立保存配置和模型，不替换固定 `reward7.38`、已有基线或评估入口。

## 统一风险几何

`vehicle_risk_geometry="multi_circle"` 将长 0.16 m、宽 0.08 m 的矩形沿纵向等分成 3 段，每段由外接圆覆盖：

\[
r=\sqrt{(L/(2n))^2+(W/2)^2},\qquad
d_{ij}=\min_{a,b}\|c_i^a-c_j^b\|-2r.
\]

`d` 是圆覆盖模型的保守净空；大于零意味着矩形不重叠。默认圆半径约 0.0481 m，额外净空 `vehicle_clearance_buffer=0.02 m`。Safety Value 成对标签改为 `g=max(-1,(b-d)/s)`，`vehicle_risk_scale=s=0.1 m`。旧参数 `safety_safe_distance` 和 `nod_safe_distance` 不再决定本分支的车身安全边界。实际矩形碰撞、道路边界检测维持原环境定义。

对全部圆对解析计算预测时间段内的最近接近距离和首次接触时间，预测使用观测速度、保持观测朝向，不使用邻车路径、意图或通信。急转弯预测误差仍然存在。

以下环节共用上述几何、余量和尺度：

- Safety Value 物理标签和环境安全余量；
- NOD 在线冲突、反事实证据及未来轨迹监督标签；
- 风险关注特征：无预测冲突时，不因中心接近或径向速度增加风险分量；
- 近车奖励：取预测风险超过安全边界的部分，防止旧中心距离惩罚继续鼓励正常会车时避让。

风险为 `exp(-1-max(d-b,-s)/s)`，安全边界对应 `exp(-1)`，责任比例及 `e=2q-1` 保留。反事实参考同时固定双方交互开始时的速度、朝向；只改变邻车观测运动，不把本车的实际转向计作邻车贡献。

横向中心间距约 0.177 m 的直行相向车辆，圆覆盖净空约 0.081 m，大于 0.02 m 余量：不启动责任交互，意见无效/中性，Safety Value 成对物理标签为负。真实横穿、正面冲突、侵入邻道仍保留风险。

## 执行变化率与 PPO 连续性

`control_rate_limits=true` 时，Actor 仍输出目标速度和前轮转角，执行前限幅：

```text
v_applied = v_observed + clip(v_desired-v_observed, -a_minus*dt, a_plus*dt)
steer_applied = steer_previous + clip(steer_desired-steer_previous, -omega*dt, omega*dt)
```

默认加速、减速上限均为 5 m/s²，转角变化率上限为 pi/2 rad/s；`dt=0.05 s` 时，限幅后的速度指令单步最多改变 0.25 m/s、转角最多改变 4.5 度。限幅指令按原 RK4 运动学模型积分，并非新增完整五状态连续执行器模型，不对连续时间 jerk 作严格保证。

Actor 的上一动作输入在本分支改用已执行速度与转角。全环境或单车重生都会清除对应转角记忆。PPO 增加直接可微的连续性损失：

\[
L_{cont}=w\mathbb E_{valid}\left[\tfrac12
\|(u_\theta^{mode}(o_k)-u_{k-1}^{applied})/[v_{max},\delta_{max}]\|^2\right],
\quad w=0.02.
\]

目标是采样时缓存的实际控制状态；打乱 minibatch 不会拼接不同车辆或时刻。梯度直接进入 Actor 与消息编码器，不经过奖励、GAE 或冻结 NOD。重置后尚无控制历史、预测碰撞 TTC 小于 0.5 s、道路边界恢复样本不参与该损失；执行变化率约束仍生效。

日志 `safety_value_metrics_list` 新增 `control_continuity_loss` 与 `control_continuity_valid_ratio`。这些机制不构成闭环稳定性或无碰撞保证。

## 从头训练：250 + 70 轮

几何标签、近车奖励、执行方式均已改变，推荐重新训练，不依赖旧权重。沿用种子 `5080868027432654403`，使用 8 车匹配问题视频密度；场景采样仍为原 CPM 交叉口。第一阶段联合训练 Actor、任务 Critic、Safety Value 和 NOD，NOD 保留几何证据及学习误差尺度方差路线，不新增 beta 或未来预测网络：

```bash
python main_training.py --method nod --config configs/current/footprint_control/01_joint.json
```

第二阶段读取第一阶段 `final`，冻结 NOD，总计 70 轮（前 20 轮为 Safety Value 预热，剩余轮次微调控制器）：

```bash
python main_training.py --method nod --config configs/current/footprint_control/02_control.json
```

模型分别保存在：

```text
checkpoints/nod_footprint_control/seed5080868027432654403/01_joint/
checkpoints/nod_footprint_control/seed5080868027432654403/02_control/
```

误差尺度监督已合并到第一阶段，无需额外的 30 轮 Candidate 阶段。所有新参数写入训练元数据，NOD/Safety Value 记录几何定义并拒绝错误混用旧中心距离权重。

## 可视化与性能确认

```bash
python main_testing.py --scenario intersection_3 --env-seed 101 --no-speed-print \
  --model-path checkpoints/nod_footprint_control/seed5080868027432654403/02_control
```

视频和速度日志位于该模型目录的 `visualization/intersection_3/envseed101_<reward前缀>/`。观察正常会车是否减速偏转、速度曲线是否仍有反复尖峰，以及真实横穿时是否有效避让。

旧模型默认中心距离几何、关闭执行限幅与连续性项，继续保持旧行为。训练奖励定义已变化，不能比较 reward 的绝对数值判断优劣；后续正式比较须统一物理执行约束，并报告碰撞、吞吐量、jerk 等实际指标。性能改善待训练和测试确认。

针对性测试命令：

```bash
python -m pytest tests/test_vehicle_geometry_control.py tests/test_nod_counterfactual.py \
  tests/test_nod_opinion.py tests/test_safety_value.py tests/test_dgppo_opinion.py -q
```
