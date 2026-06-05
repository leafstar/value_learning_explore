# Angel/Demon 固定策略 Value Learning 小实验：简短讲解版

这个实验想回答一个问题：

```text
在只有最终 trajectory-level reward 的情况下，
prefix-level value function / critic 能不能学好？
```

它对应到 LLM RL 里的直觉是：

```text
prefix = prompt + partial completion
最终 reward = 整个 completion 的 outcome reward
critic = 根据 prefix 预测最终 reward 的 value model
```

当前实验只研究 value learning，不包含 actor 学习、TD、PPO 或 GRPO。

## 1. 环境

环境里只有两种地块：

```text
A = Angel
D = Demon
```

state 是完整历史 prefix，例如：

```text
""
"A"
"AA"
"AAAD"
```

默认固定策略是：

```text
P(A) = 0.8
P(D) = 0.2
```

默认轨迹长度是：

```text
T = 8
```

最终 reward 是：

```text
如果整条轨迹全是 A，reward = +1
只要出现过 D，reward = -1
```

所以：

```text
V*(AAAD) = -1
```

因为这个 prefix 里已经出现过 Demon。

## 2. 两个比较层面

这个实验有两个比较层面。

第一层，也是更重要的一层，是环境反馈形式的比较：

```text
trajectory-level fixed-length feedback
vs
early-stop immediate termination feedback
```

第二层，是 value function 表示方式的比较：

```text
tabular critic
vs
linear-prefix function approximation critic
vs
neural-prefix function approximation critic
```

我们更关注第一层：  
也就是 trajectory-level 最终反馈，相比于 early-stop 这种更直接的反馈，会不会让 prefix-level value learning 更困难。

第二层的作用是辅助判断：  
这种困难在 tabular critic 和不同 function approximation critic 下分别表现如何。

## 3. 两种反馈/终止设定

第一种是 `fixed_length`，也就是 trajectory-level terminal reward：

```text
不管是否遇到 D，都走满 T 步。
最后再根据整条 trajectory 给 +1 或 -1。
```

例子：

```text
A A D A A A D A
```

虽然中间已经遇到 D，但仍然走满 8 步，最后 reward 是 `-1`。

默认 `T = 8` 时，history state 数量是：

```text
2^(T+1) - 1 = 511
```

第二种是 `early_termination`：

```text
一旦遇到 D，立刻终止并得到 -1。
```

例子：

```text
A A D
```

到 D 就停。

默认 `T = 8` 时，可达 state 只有：

```text
1 + 2T = 17
```

所以这两个设定的一个核心区别是：

```text
fixed_length 保留了大量 Demon 之后的历史状态；
early_stop 直接把这些状态剪掉了。
```

## 4. True Value

true value 可以解析计算。

只要 state 里已经有 `D`：

```text
V*(s) = -1
```

如果 state 是全 A prefix，长度为 `t`：

```text
V*(A^t) = 2 * 0.8^(T - t) - 1
```

直觉是：

```text
后面剩下的步数必须全是 A，最终才会成功。
```

## 5. Value Learning

每次采样一条 trajectory，最后得到一个最终 reward：

```text
G ∈ {-1, +1}
```

然后这条 trajectory 里的所有 prefix 都用同一个 `G` 来训练 critic。

比如：

```text
"", "A", "AA", "AAD", "AADA", ...
```

如果最终 reward 是 `-1`，那么这些 prefix 都向 `-1` 更新。

这就是 Monte Carlo return regression：

```text
V(s) <- V(s) + alpha * (G - V(s))
```

## 6. 三种 Critic

第一个是 `tabular critic`：

```text
每个 history string 单独存一个 value。
```

它可以记住具体 prefix，但 state space 会随 `T` 指数增长。

第二个是 `linear-prefix critic`：

```text
V_hat(s) = w · phi(s)
```

特征包括：

```text
1. bias
2. len(s) / T
3. 每个位置是不是 A
4. 每个位置是不是 D
```

默认 `T = 8` 时，特征维度是：

```text
18
```

注意，这里没有直接给它 `has_demon` 这个完美特征。  
所以它需要从 prefix 结构中自己学出哪些状态会失败。

第三个是 `neural-prefix critic`：

```text
V_hat(s) = MLP(phi(s))
```

它使用和 linear-prefix 一样的输入特征，但多了一层非线性 hidden layer。  
这个模型可以表达类似“任意位置出现过 D”这样的非线性规则，所以它用来测试：

```text
更强的 function approximation 能不能缓解 trajectory-level feedback 下的 value 学习困难。
```

## 7. 图上的 RMS Error

图的纵坐标是：

```text
Update-weighted RMS error to true value
```

它衡量：

```text
critic 预测的 V(s) 和解析 true value V*(s) 差多少。
```

RMS 是按 state-update 次数加权的误差，不是 uniform average。

更具体地说：

```text
某个 state 在 RMS 里的权重
= 这个 state 的期望更新次数 / 所有 state 的期望总更新次数
```

所以如果 `A` 在 early-stop 下被更新的概率是 `0.8`，这表示它每条 episode
平均被更新 `0.8` 次；放到整体 RMS 里时，还要除以每条 episode 的期望总
state update 数。

对于 `fixed_length`：

```text
RMS 覆盖所有长度 0 到 T 的 histories。
默认一共 511 个 state。
```

对于 `early_termination`：

```text
RMS 只覆盖 early-stop 下可达的 states。
默认一共 17 个 state。
```

所以比较两种 setting 时要注意：

```text
它们的 RMS 不是在同一批 states 上算的。
fixed_length 的评估空间更大，也更接近 trajectory-level outcome feedback 的困难。
early_stop 的评估空间更小，因为环境已经提前剪掉了 Demon 后状态。
```

## 8. 当前结果怎么看

默认设定：

```text
T = 8
p_D = 0.2
episodes = 20000
```

图里有六条曲线：

```text
trajectory-level / tabular
trajectory-level / linear-prefix
trajectory-level / neural-prefix
early-stop / tabular
early-stop / linear-prefix
early-stop / neural-prefix
```

现在所有图默认都使用多个 random seed：

```text
默认 num_seeds = 5
实线/虚线 = 5 个 seed 的均值
阴影 = 1 个标准差
```

如果只想画单个 seed，可以运行：

```text
python value_experiment.py --num-seeds 1
```

读图时主比较是：

```text
同一种 critic 下，trajectory-level 曲线 vs early-stop 曲线。
```

也就是说：

```text
trajectory-level / tabular      vs early-stop / tabular
trajectory-level / linear       vs early-stop / linear
trajectory-level / neural       vs early-stop / neural
```

这比单纯比较：

```text
tabular vs linear vs neural
```

更接近我们真正关心的问题。

`AAAD` 这个 state 只是一个 sanity check，用来确认：

```text
只要历史中出现 D，true value 就是 -1。
```

它不是主要证据。主要证据应该看整体 RMS curve。

## 9. 主要观察

从当前结果看：

```text
tabular critic 基本能学得比较好。

linear-prefix critic 明显更差，尤其是在 trajectory-level / fixed-length
这个设定下。

neural-prefix critic 比 linear-prefix 好很多，说明之前 linear 很差，
有一部分确实是函数类表达能力不足。
```

所以现在的结论要更谨慎：

```text
这个实验不是说明 trajectory-level feedback 一定让 value 更差；
它说明 trajectory-level outcome reward 下，critic 学习难度会强烈依赖
value function 的表示能力，以及 RMS 按 state-update 次数加权后的状态分布。
```

读图时仍然应该按同一种 critic 内部比较：

```text
tabular critic 下，可以比较 trajectory-level / tabular 和 early-stop / tabular；
linear critic 下，可以比较 trajectory-level / linear 和 early-stop / linear；
neural critic 下，可以比较 trajectory-level / neural 和 early-stop / neural。
```

另外，function approximation 是第二个观察层面：

```text
linear-prefix critic 的整体 RMS error 通常比 tabular 更高、更不稳定；
neural-prefix critic 通常比 linear-prefix 好，说明 nonlinear approximator
能学到一些 linear 学不到的 prefix 规则，比如“某个位置出现过 D”。
```

当前更核心的点是：

```text
trajectory-level terminal feedback 会把最终 outcome 压到所有 prefix 上，
这会制造一个高噪声、长 horizon 的 prefix value prediction 问题；
critic 能不能学好，取决于数据分布和函数近似能力。
```

## 10. 一句话总结

```text
这个 toy experiment 主要展示：
在固定 policy 下，trajectory-level 最终奖励会把 value learning 变成
prefix-level outcome prediction；linear critic 容易学差，neural critic
能缓解一部分，但这仍然只是 critic 难学机制的 toy analogue。
```

## 11. 新增诊断图

为了分析为什么 early-stop 曲线看起来 variance 更大，现在额外加了三个诊断：

```text
1. all-A states 的 RMS 单独画
2. D-containing states 的 RMS 单独画
3. 多个 random seed 的 mean ± std
```

对应输出文件是：

```text
outputs/subgroup_rms_curves.png
outputs/multiseed_total_rms.csv
```

其中 `subgroup_rms_curves.png` 是基于 `num_seeds` 个 random seed 的 mean ± std；
`multiseed_total_rms.csv` 保存 total RMS 的均值和标准差数值。

这个诊断想验证的解释是：

```text
early-stop 的可达 state 更少，
但 RMS 权重更集中在 all-A prefix 上。

all-A prefix 的 Monte Carlo target 仍然有未来随机性，
所以曲线会更抖。

fixed-length 虽然 state space 更大，
但包含很多已经出现 D 的状态；
这些状态的 target 恒为 -1，
反而会稳定整体 RMS 曲线。
```
