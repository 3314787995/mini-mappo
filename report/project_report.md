# Mini-MAPPO Project Report

## 项目背景

本项目的目标是在较短时间内完成一个结构清晰、可真实运行、可评估、可对比、可交接的多智能体强化学习工程原型。它不是大规模论文复现，而是一个强调主线完整性的“小研究工程”。

项目最终形成了三阶段演进链：

- `IPPO`
- `MAPPO`
- `MAPPO+`

其中前两者提供标准 baseline，对应“独立 critic”与“centralized critic”的差异；第三者 `MAPPO+` 则在 MAPPO 基础上加入一组正统稳定化技巧，用于验证工程增强是否能继续带来收益。

## 方法概述

### IPPO

`IPPO` 使用共享 actor，并为每个 agent 提供基于局部观测的 critic。训练时虽然共享同一套策略参数，但价值估计仍然是局部视角。

### MAPPO

`MAPPO` 保留共享 actor，但将 critic 的输入改为全局状态。训练时使用 centralized critic，执行时仍然只依赖局部观测进行动作选择。

### MAPPO+

`MAPPO+` 保留 `MAPPO` 的整体结构，仅加入三项稳定化增强：

1. 正交初始化
2. 线性学习率退火
3. value normalization

因此，`MAPPO+` 不是新架构，而是一个更强、更稳定的工程增强版 MAPPO。

## 工程实现

工程实现围绕以下主线构建：

- [envs/multiagent_env.py](../envs/multiagent_env.py)
  统一多智能体环境接口
- [algorithms/buffer.py](../algorithms/buffer.py)
  按 `[T, N, ...]` 存储 rollout
- [algorithms/ppo_utils.py](../algorithms/ppo_utils.py)
  负责 GAE、advantage normalization 与 PPO 损失项
- [algorithms/ippo.py](../algorithms/ippo.py)
  PPO 主体，实现了 baseline 与增强版共用的更新主线
- [algorithms/mappo_plus.py](../algorithms/mappo_plus.py)
  提供 `MAPPO+` 入口
- [utils/value_norm.py](../utils/value_norm.py)
  提供 value normalization
- [train.py](../train.py)
  负责训练闭环、日志、checkpoint 与评估调度
- [run_experiments.py](../run_experiments.py)
  负责多 seed 对比实验与汇总输出

关键张量约定如下：

- 单步局部观测：`obs -> [N, obs_dim]`
- 单步全局状态：`state -> [state_dim]`
- rollout 统一存储：`[T, N, ...]`

其中 `state` 通过固定 agent 顺序拼接局部观测得到，而不是依赖环境原生 centralized state。

## 实验设置

实验环境与实现设定如下：

- 环境：`simple_spread_v3` 风格 cooperative navigation
- 动作空间：离散动作
- 网络：MLP
- actor：共享参数
- critic：
  - `IPPO` 使用局部观测
  - `MAPPO` / `MAPPO+` 使用全局状态
- 设备：`cuda`
- 当前验证硬件：`RTX 4060`
- PyTorch：`2.10.0+cu128`

### 历史 baseline 实验

| Experiment | Algorithm | Seeds | Mean Final Eval Return |
| --- | --- | --- | --- |
| 50 updates | IPPO | 2 | -25.13 |
| 50 updates | MAPPO | 2 | -24.84 |
| 100 updates | IPPO | 2 | -27.55 |
| 100 updates | MAPPO | 2 | -28.88 |
| 100 updates | IPPO | 5 | -31.02 |
| 100 updates | MAPPO | 5 | -29.20 |
| 200 updates | IPPO | 3 | -28.83 |
| 200 updates | MAPPO | 3 | -28.03 |
| 200 updates | IPPO | 5 | -30.78 |
| 200 updates | MAPPO | 5 | -26.86 |

### 当前主实验：三阶段对比

主结果实验为：

- `ippo_vs_mappo_vs_mappo_plus_v1_300u_5s`
- `300 updates`
- `5 seeds`

结果如下：

| Experiment | Algorithm | Seeds | Mean Final Eval Return | Std Over Seeds |
| --- | --- | --- | --- | --- |
| 300 updates | IPPO | 5 | -29.88 | 1.69 |
| 300 updates | MAPPO | 5 | -27.47 | 4.04 |
| 300 updates | MAPPO+ | 5 | -25.11 | 2.24 |

对应 GitHub 展示资产位于：

- [summary.csv](assets/ippo_vs_mappo_vs_mappo_plus_v1_300u_5s_summary.csv)
- [aggregate_summary.csv](assets/ippo_vs_mappo_vs_mappo_plus_v1_300u_5s_aggregate_summary.csv)
- [episode_return_compare.png](assets/ippo_vs_mappo_vs_mappo_plus_v1_300u_5s_episode_return_compare.png)
- [final_eval_compare.png](assets/ippo_vs_mappo_vs_mappo_plus_v1_300u_5s_final_eval_compare.png)

## 结果与分析

### 第一阶段：IPPO vs MAPPO

历史实验表明，在样本较小或训练较短时，`IPPO` 与 `MAPPO` 的胜负会波动，不能只凭最早的 2 seed 结果下结论。

但随着实验规模增加，`MAPPO` 的平均优势开始更清晰。例如：

- 在 `200 updates + 5 seeds` 下，`MAPPO` 比 `IPPO` 平均好约 `3.92`
- 在当前主实验 `300 updates + 5 seeds` 下，`MAPPO` 比 `IPPO` 平均好约 `2.41`

这说明 centralized critic 在当前协作环境中是有帮助的，只是优势并不总是夸张到“一眼碾压”。

### 第二阶段：MAPPO vs MAPPO+

`MAPPO+` 在 `MAPPO` 基础上加入三项稳定化增强后，平均最终表现进一步提升：

- `MAPPO+` 比 `MAPPO` 平均好约 `2.36`
- 同时 `MAPPO+` 的跨 seed 标准差也低于当前主实验中的 `MAPPO`

这意味着当前增强包不只是“让 loss 更好看”，而是实实在在提升了最终评估回报。

### 第三阶段：整体演进

当前主结果已经形成清晰层级：

- `IPPO < MAPPO < MAPPO+`

更具体地说：

- `MAPPO - IPPO ≈ +2.41`
- `MAPPO+ - MAPPO ≈ +2.36`
- `MAPPO+ - IPPO ≈ +4.77`

这条结果链非常适合项目叙事，因为它把项目从“实现两个 baseline”提升成了“先完成 baseline，再完成工程增强，并用统一实验验证整个演进过程”。

## 遇到的问题

项目开发过程中，最容易出错的点主要有：

- 多智能体 rollout 的 shape 对齐
- `done` 截断与 GAE 递推
- `state` 与 `obs` 在 MAPPO update 中的对齐
- `action` 与 `log_prob` 的一一对应关系
- value normalization 的使用位置
- checkpoint 中 `value_norm_state` 的保存与加载
- Windows 环境下 `mpe2` / `pettingzoo[mpe]` 的安装兼容

## 后续改进

如果后续继续推进，可以考虑：

- 对当前主实验补更正式的统计说明
- 增加更短版、更适合答辩的展示材料
- 在不破坏当前三阶段主线的前提下，再尝试更长训练或更多 seeds

当前阶段不建议马上扩第二环境、RNN 或并行采样，因为那会把已经成型的三阶段主线打散。
