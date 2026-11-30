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
