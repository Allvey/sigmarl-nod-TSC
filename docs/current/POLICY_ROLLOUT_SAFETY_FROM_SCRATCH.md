# 从零训练：策略轨迹 Safety Value 与意见自适应安全更新

本分支将未来风险的估计交给跟随当前确定性策略采集轨迹的 Safety Value，
不再将“保持一个动作 1 秒”的预测违反量直接用于 PPO。
共两个阶段，无需额外的 NOD 单训、Value 补训或校准命令。
这里实现的是学习型安全引导，不是动作投影器，也不构成无条件的零碰撞保证。

## 两阶段训练与权重衔接

| 阶段 | 轮数 | Actor / 任务 Critic / 消息编码器 | NOD | Safety Value | 安全信号进入 PPO |
|---|---:|---|---|---|---|
| 01_joint | 250 | 随机初始化，任务 PPO | 随机初始化，监督学习 | 随机初始化，独立策略轨迹回归 | 关闭 |
| 02_control | 70 | 从第一阶段 final 继续更新 | 冻结参数，在线意见仍演化 | 继续跟踪当前策略 | 开启，前 10 轮渐增 |

两阶段均为 8 车、CPM_mixed 交叉口分布、种子 5080868027432654403。
每轮 4096 环境帧、32 环境、每段 128 步（6.4 秒）。
Safety 另设 32 个独立环境，每轮采集 128 步确定性策略轨迹。
第二阶段学习率为 Actor/任务 Critic 1e-5、消息编码器 3e-5、Safety Value 3e-4；
PPO KL 提前停止阈值为 0.005。这组参数是待训练的新候选，尚没有正式性能结论。

在项目根目录、激活 sigmarl-nod 环境后依次执行：

~~~bash
python main_training.py --method nod --config configs/current/policy_rollout_safety/01_joint.json
~~~

第一阶段结束后：

~~~bash
python main_training.py --method nod --config configs/current/policy_rollout_safety/02_control.json
~~~

统一输出根目录：

~~~text
checkpoints/nod_policy_rollout_safety/seed5080868027432654403/
├── 01_joint/
│   ├── final_policy.pth
│   ├── final_critic.pth
│   ├── final_nod.pth
│   ├── final_safety_value.pth
│   └── final_data.json
└── 02_control/
    └── 同上，并保留最佳奖励对应的 reward* 完整模型组
~~~

第二阶段固定读取 01_joint/final 同一次训练的完整模型组，
不混用不同轮次的最优 Actor、NOD 和 Value。
最佳奖励模型保存产生该轮轨迹的更新前权重；final 保存末次优化后的权重。
final_data.json 明确标注最后一轮采集奖励不是最终权重重新评估的分数，
并记录初始化来源与当前参数。新旧 Value 输入契约不同，禁止静默加载旧结构的 Value。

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

道路开关 **road_safety_geometry="physical"** 使用可行驶路面区域的并集：

- 同一路面内部的车道划分线、连接段接缝被合并，不作为碰撞边界。
- 外路缘、中央岛及其他实际非路面区域保留。
- 开放道路端口沿其方向延长 0.3 米，避免车辆驶出参考路径时先撞上人工端盖。
- CPM、intersection_1/2/3、on_ramp_1、roundabout_1、roundabout_realistic、bottleneck_1
  对应的世界坐标资产放入 assets/maps/physical/；CPM_entire 与 CPM_mixed 共用 CPM 资产。

令 \(d_{\rm road}\) 为整个矩形车身到路缘的有符号间隔：
车身完整位于路面内时为精确的线段最小距离；发生越界、穿越路缘或覆盖岛体时非正。
越界后的负值是风险代理量，不宣称是精确穿透深度。

\[
g_{i,\rm road}=\max\left(-1,\frac{0.005-d_{\rm road}}{0.05}\right).
\]

因此实际接触边界之前 5 毫米已产生正风险。
道路碰撞计数使用相同路面包含/相交测试，道路接近惩罚使用同一份车身间隔。
参考路径的跟踪观测仍保留，用于告诉车辆应该往哪里开。
路面资产是根据已有地图生成的仿真道路模型，并非对实景路缘精度的保证。
旧配置默认 legacy，保持旧实验的道路处理。
离线重建资产可执行 python -m scripts.build_physical_road_assets，仅重建需要 Shapely；
训练/测试读取 JSON，不需要额外几何库。加载核对源地图哈希，防止地图变更后误用旧资产。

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
目标分离梯度，每轮独立优化 Value 4 个 epoch。

## 意见如何影响 Actor

意见继续来自现有 NOD：几何责任/缓解证据，固定 \(b=0,s=1\)，
监督学习风险注意、GRU 历史和证据误差尺度
（**nod_variance_supervision="evidence_error"**）。
第二阶段固定这些参数，但在线状态仍按车辆运动更新。

两条控制路径：

- 在线意见/历史 → 现有消息编码器 → Actor 的即时动作分布。
- 当前意见 → 成对约束系数 \(\alpha_{ij}\) → Safety Value 违反量 → PPO Actor 优势。

设第二阶段已完成 Value 拟合批数为 \(k\)，当前更新的渐增系数为
\(r=\min(1,(k+1)/10)\)。在当前物理和 Value 都处于安全侧，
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

无需再单独运行一个长验证阶段。第一阶段结束后可直接进入第二阶段。
关键日志包括：各类目标正风险占比、正风险漏判/低估指标、观测下界抬高计数、
barrier_enabled/ready/ramp/weight、opinion_alpha_effective_span、
opinion_applied_count、opinion_pair_flip_rate、opinion_advantage_changed_rate、
actor_updates 与 KL 提前停止。它们是机制/训练采样诊断，不是独立测试结果。

训练完成后，用现有可视化入口：

~~~bash
python main_testing.py --method nod \
  --model-path checkpoints/nod_policy_rollout_safety/seed5080868027432654403/02_control \
  --scenario intersection_3 --env-seed 101 --no-speed-print
~~~

同样可以把模型路径改为 01_joint，在同场景/种子下比较。
界面保留 A1 对邻车的 \(z/\alpha\)，新模型增加物理道路 g/V；
α 显示读取该权重的渐增状态，不会把未完全启用的跨度显示成满跨度。
视频及数据路径由 [Test output] 输出，位于对应模型目录的 visualization/ 中。
可视化默认使用该目录最佳奖励完整模型组，不是自动选择 final。

优先观察车道内部虚线不造成道路接触、相邻会车不过度减速、
真正交叉冲突能提前调整动作，并结合碰撞、速度与堵塞判断性能。
接口测试通过只说明实现链路与语义成立；正式性能需根据训练后的数据确认。
