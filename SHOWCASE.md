# Mini-MAPPO Showcase

如果你只想快速看这个项目做成了什么、结果如何、有什么价值，请优先看这一页。

## 一句话介绍

这是一个多智能体强化学习小型研究工程原型，围绕 `IPPO -> MAPPO -> MAPPO+` 三阶段演进展开，并在统一协作环境中完成了可复现实验对比。

## 这项目最终做成了什么

我没有把项目停留在“只把两个 baseline 跑起来”的层面，而是完整做成了三层结果：

1. `IPPO`
   多智能体 PPO 基线版本
2. `MAPPO`
   在 IPPO 基础上引入 centralized critic
3. `MAPPO+`
   在 MAPPO 上加入一组工程稳定化增强：
   - 正交初始化
   - 线性学习率退火
   - value normalization

同时，整个工程主线是完整的，不只是算法代码：

- 可训练
- 可评估
- 可画图
- 可保存与加载 checkpoint
- 可多 seed 自动对比
- 可由下一位协作者直接接手

## 主结果

当前最核心的正式实验为：

- 实验名：`ippo_vs_mappo_vs_mappo_plus_v1_300u_5s`
- 训练长度：`300 updates`
- 随机种子：`5 seeds`
- 设备：`RTX 4060 / cuda`

聚合结果如下：

| Algorithm | Mean Final Eval Return | Std Over Seeds |
| --- | --- | --- |
| IPPO | -29.88 | 1.69 |
| MAPPO | -27.47 | 4.04 |
| MAPPO+ | -25.11 | 2.24 |

关键结论：

- `MAPPO` 相比 `IPPO` 平均提升约 `2.41`
- `MAPPO+` 相比 `MAPPO` 平均提升约 `2.36`
- `MAPPO+` 相比 `IPPO` 平均提升约 `4.77`

最终形成了清晰层级：

## `IPPO < MAPPO < MAPPO+`

## 最值得展示的图

![Training Curve](report/assets/ippo_vs_mappo_vs_mappo_plus_v1_300u_5s_episode_return_compare.png)

![Final Eval Compare](report/assets/ippo_vs_mappo_vs_mappo_plus_v1_300u_5s_final_eval_compare.png)

主实验结果文件：

- [三阶段 summary.csv](report/assets/ippo_vs_mappo_vs_mappo_plus_v1_300u_5s_summary.csv)
- [三阶段 aggregate_summary.csv](report/assets/ippo_vs_mappo_vs_mappo_plus_v1_300u_5s_aggregate_summary.csv)
- [三阶段训练曲线图](report/assets/ippo_vs_mappo_vs_mappo_plus_v1_300u_5s_episode_return_compare.png)
- [三阶段最终评估对比图](report/assets/ippo_vs_mappo_vs_mappo_plus_v1_300u_5s_final_eval_compare.png)

## 为什么这个结果值得讲

这个项目的价值不只是“实现了一个算法”，而是把一个很常见但容易停留在半成品的题目，推进成了一条完整的工程研究演进链：

- 先完成 baseline
- 再验证 centralized critic 的帮助
- 再验证合理的工程增强是否还能继续带来收益

因此它更像一个小型研究工程，而不是只会跑单次脚本的课程作业。

## 30 秒介绍版本

“我做了一个多智能体强化学习小型研究工程，主线是从 IPPO 到 MAPPO，再到我做的增强版 MAPPO+。项目不仅能训练和评估，还支持多 seed 自动实验、checkpoint、画图和文档化接手。当前主实验在统一设置下得到清晰结果：IPPO < MAPPO < MAPPO+，说明 centralized critic 和进一步的稳定化工程增强都能带来可观收益。”

## 60 秒介绍版本

“这个项目的定位不是大规模论文复现，而是做一个结构完整、可真实运行的小研究工程。我先实现了 IPPO 作为 baseline，再升级到使用 centralized critic 的 MAPPO，最后在 MAPPO 上加入正交初始化、学习率退火和 value normalization，做成增强版 MAPPO+。整个仓库不仅有训练和评估，还包括 checkpoint、日志、曲线、自动化实验和接手文档。当前最强的一轮正式实验是 300 updates、5 seeds 的三算法对比，结果形成了很清楚的层级：IPPO < MAPPO < MAPPO+。这说明 baseline 的演进和工程增强都确实带来了收益。”

## 如果对方还想继续看

按这个顺序继续看：

1. [README.md](README.md)
2. [report/project_report.md](report/project_report.md)
3. [docs/HANDOFF.md](docs/HANDOFF.md)
4. [report/presentation_brief.md](report/presentation_brief.md)
