# HANDOFF

这个文件面向下一位继续写代码的人，不面向第一次看项目简介的人。接手前优先看这里。

## 1. 当前状态

当前仓库已经完成三阶段主线：

- `IPPO`
- `MAPPO`
- `MAPPO+`

其中：

- `IPPO`：局部 critic baseline
- `MAPPO`：centralized critic baseline
- `MAPPO+`：在 MAPPO 上加入稳定化增强的工程增强版

当前主结果已经不再是脚手架验证，而是真实跑完的一轮正式三者实验：

```powershell
python run_experiments.py --algorithms ippo mappo mappo_plus --seeds 42 43 44 45 46 --total-updates 300 --eval-episodes 10 --device cuda --experiment-name ippo_vs_mappo_vs_mappo_plus_v1_300u_5s
```

## 2. 当前最重要的结果

GitHub 版主结果资产统一放在：

- [主实验 summary.csv](../report/assets/ippo_vs_mappo_vs_mappo_plus_v1_300u_5s_summary.csv)
- [主实验 aggregate_summary.csv](../report/assets/ippo_vs_mappo_vs_mappo_plus_v1_300u_5s_aggregate_summary.csv)
- [主实验训练曲线图](../report/assets/ippo_vs_mappo_vs_mappo_plus_v1_300u_5s_episode_return_compare.png)
- [主实验最终评估图](../report/assets/ippo_vs_mappo_vs_mappo_plus_v1_300u_5s_final_eval_compare.png)

当前主结果聚合值：

- `IPPO` 平均最终评估回报约 `-29.88`
- `MAPPO` 平均最终评估回报约 `-27.47`
- `MAPPO+` 平均最终评估回报约 `-25.11`

关键差值：

- `MAPPO - IPPO ≈ +2.41`
- `MAPPO+ - MAPPO ≈ +2.36`
- `MAPPO+ - IPPO ≈ +4.77`

目前最稳妥的说法是：

- 三者已经形成清晰层级：`IPPO < MAPPO < MAPPO+`
- `MAPPO` 的 centralized critic 是有帮助的
- `MAPPO+` 的稳定化增强进一步提升了平均表现
- 这足以支撑“三阶段工程演进”这条主叙事

## 3. `MAPPO+` 到底改了什么

`MAPPO+` 没有改变主数据流，也没有改环境、动作空间或 actor 共享方式，只增加了三项稳定化技巧：

1. 正交初始化
2. 线性学习率退火
3. value normalization

这三项增强都通过配置控制，不会反向污染现有 `IPPO` / `MAPPO` baseline。

关键配置入口：

- [configs/mappo_plus.yaml](../configs/mappo_plus.yaml)
- [configs/default.yaml](../configs/default.yaml)

关键配置键：

- `model.orthogonal_init`
- `model.actor_head_gain`
- `model.critic_head_gain`
- `train.lr_anneal`
- `train.use_value_normalization`

## 4. 代码主路径

- 训练入口：[train.py](../train.py)
- 评估入口：[evaluate.py](../evaluate.py)
- 实验入口：[run_experiments.py](../run_experiments.py)
- 环境封装：[envs/multiagent_env.py](../envs/multiagent_env.py)
- 采样逻辑：[runners/rollout_runner.py](../runners/rollout_runner.py)
- 评估逻辑：[runners/eval_runner.py](../runners/eval_runner.py)
- PPO 主体：[algorithms/ippo.py](../algorithms/ippo.py)
- MAPPO+ 声明：[algorithms/mappo_plus.py](../algorithms/mappo_plus.py)
- checkpoint：[utils/checkpoint.py](../utils/checkpoint.py)
- value normalization：[utils/value_norm.py](../utils/value_norm.py)

## 5. 关键约定

这些约定不要随手改：

- 主环境：`simple_spread_v3` 风格协作环境
- 动作空间：离散动作
- actor：共享参数
- `IPPO` critic 输入：`obs`
- `MAPPO` / `MAPPO+` critic 输入：`state`
- `state` 的构造方式：按固定 agent 顺序拼接局部观测
- rollout 存储格式：`[T, N, ...]`

关键 shape：

- `obs -> [N, obs_dim]`
- `state -> [state_dim]`
- `obs_buffer -> [T, N, obs_dim]`
- `state_buffer -> [T, state_dim]`
- `actions -> [T, N]`
- `rewards -> [T, N]`
- `dones -> [T, N]`

展平规则：

- actor batch：`[T, N, obs_dim] -> [T*N, obs_dim]`
- MAPPO critic batch：`[T, state_dim] -> [T, N, state_dim] -> [T*N, state_dim]`

## 6. checkpoint 新约定

如果算法启用了 value normalization，checkpoint 里现在会额外保存：

- `value_norm_state`

因此接手时不要把它当成多余字段删掉。`evaluate.py` 已经支持正确加载。

## 7. 当前最值得直接复用的命令

最小功能验证：

```powershell
python train.py --config configs/mappo_plus.yaml --total-updates 20 --seed 42 --device cuda --run-name mappo_plus_smoke_20u_seed42
python evaluate.py --config configs/mappo_plus.yaml --checkpoint outputs/runs/mappo_plus/seed_42/mappo_plus_smoke_20u_seed42/checkpoints/latest.pt --device cuda --episodes 4
```

增强版 pilot：

```powershell
python run_experiments.py --algorithms mappo mappo_plus --seeds 42 43 --total-updates 100 --eval-episodes 10 --device cuda --experiment-name mappo_vs_mappo_plus_pilot_100u_2s
```

当前主结果实验：

```powershell
python run_experiments.py --algorithms ippo mappo mappo_plus --seeds 42 43 44 45 46 --total-updates 300 --eval-episodes 10 --device cuda --experiment-name ippo_vs_mappo_vs_mappo_plus_v1_300u_5s
```

## 8. 常见风险与排查

- 如果训练出现 `nan`，优先检查：
  - `done` 截断
  - GAE 递推
  - 新旧 `log_prob` 对齐
  - value normalization 是否被错误地用于 actor 分支
- 如果 `MAPPO+` checkpoint 加载异常，先检查 `value_norm_state`
- 如果实验结果异常差，先确认是不是误用了 CPU 环境或没有进入 `mini_mappo` conda 环境
- 当前 shell 默认 `python` 不是目标解释器，建议明确使用 `mini_mappo` 环境

## 9. 如果还要继续推进，下一步做什么

当前最合理的后续顺序：

1. 先把报告图表和结论再打磨一轮
2. 再补更紧凑的展示材料或答辩话术
3. 如果还要继续加实验，再考虑更长训练或更系统的统计说明

不建议现在马上开第二环境、RNN 或并行采样，因为会把当前已经成型的三阶段主线打散。
