# Mini-MAPPO

一个面向展示与交接的小型多智能体强化学习研究工程原型，围绕三阶段演进主线展开：

**`IPPO -> MAPPO -> MAPPO+`**

当前项目不只是“把 baseline 跑起来”，而是完成了：

- 统一环境封装
- 训练 / 评估 / checkpoint / 曲线闭环
- 多 seed 自动实验
- 三阶段结果对比
- 面向协作者的接手文档

## 快速入口

| 你想看什么 | 入口 |
| --- | --- |
| 最快看懂项目 | [SHOWCASE.md](SHOWCASE.md) |
| 口头展示版本 | [report/presentation_brief.md](report/presentation_brief.md) |
| 完整技术报告 | [report/project_report.md](report/project_report.md) |
| 协作者接手说明 | [docs/HANDOFF.md](docs/HANDOFF.md) |
| 上传 GitHub 说明 | [GITHUB_UPLOAD.md](GITHUB_UPLOAD.md) |

## 主结果一眼看懂

当前最核心的正式实验：

- 实验名：`ippo_vs_mappo_vs_mappo_plus_v1_300u_5s`
- 训练长度：`300 updates`
- 随机种子：`5 seeds`
- 设备：`RTX 4060 / CUDA`

### 聚合结果

| Algorithm | Mean Final Eval Return | Std Over Seeds |
| --- | --- | --- |
| IPPO | -29.88 | 1.69 |
| MAPPO | -27.47 | 4.04 |
| MAPPO+ | -25.11 | 2.24 |

关键差值：

- `MAPPO` 相比 `IPPO` 平均提升约 `2.41`
- `MAPPO+` 相比 `MAPPO` 平均提升约 `2.36`
- `MAPPO+` 相比 `IPPO` 平均提升约 `4.77`

## 当前主结论

## `IPPO < MAPPO < MAPPO+`

这条结果链意味着：

- centralized critic 在当前协作环境中是有帮助的
- 在 MAPPO 基础上继续做正统稳定化增强，能够带来进一步收益
- 项目已经从“两个 baseline”进化成了“可解释的三阶段工程演进”

## 结果图

### 最终评估对比

![Final Eval Compare](report/assets/ippo_vs_mappo_vs_mappo_plus_v1_300u_5s_final_eval_compare.png)

### 训练曲线对比

![Training Curve](report/assets/ippo_vs_mappo_vs_mappo_plus_v1_300u_5s_episode_return_compare.png)

主结果文件：

- [summary.csv](report/assets/ippo_vs_mappo_vs_mappo_plus_v1_300u_5s_summary.csv)
- [aggregate_summary.csv](report/assets/ippo_vs_mappo_vs_mappo_plus_v1_300u_5s_aggregate_summary.csv)
- [episode_return_compare.png](report/assets/ippo_vs_mappo_vs_mappo_plus_v1_300u_5s_episode_return_compare.png)
- [final_eval_compare.png](report/assets/ippo_vs_mappo_vs_mappo_plus_v1_300u_5s_final_eval_compare.png)

## 这个仓库里有什么

### 算法层

- `IPPO`：基础 baseline
- `MAPPO`：centralized critic baseline
- `MAPPO+`：MAPPO + 正交初始化 + 线性学习率退火 + value normalization

### 工程层

- 统一多智能体环境封装
- 共享 actor、PPO 更新、GAE、buffer
- 训练、评估、日志、checkpoint、画图
- 多 seed 实验汇总与聚合统计

### 协作层

- README 首页说明
- `SHOWCASE.md` 对外展示
- `docs/HANDOFF.md` 接手文档
- `project_status.txt` 当前完成度说明

## 快速运行

推荐使用 `Python 3.12` conda 环境。

### GPU 环境

```powershell
conda create -n mini_mappo python=3.12 -y
conda activate mini_mappo
pip install -r requirements.txt
pip install -r requirements-gpu-cu128.txt
```

### CPU 环境

```powershell
pip install -r requirements-cpu.txt
```

### 训练

```powershell
python train.py --config configs/ippo.yaml --device cuda
python train.py --config configs/mappo.yaml --device cuda
python train.py --config configs/mappo_plus.yaml --device cuda
```

### 主实验

```powershell
python run_experiments.py --algorithms ippo mappo mappo_plus --seeds 42 43 44 45 46 --total-updates 300 --eval-episodes 10 --device cuda --experiment-name ippo_vs_mappo_vs_mappo_plus_v1_300u_5s
```

## 仓库导航

| 目录 / 文件 | 作用 |
| --- | --- |
| `configs/` | 所有训练配置 |
| `algorithms/` | IPPO / MAPPO / MAPPO+ 核心实现 |
| `envs/` | 多智能体环境封装 |
| `runners/` | rollout 与评估执行逻辑 |
| `utils/` | checkpoint、plot、value norm 等工具 |
| `report/assets/` | GitHub 展示用主结果图和汇总文件 |

## 适合怎么展示给别人

如果你要把这个仓库发给老师、同学、实验室或面试官，推荐顺序：

1. 先看这个首页
2. 再看 [SHOWCASE.md](SHOWCASE.md)
3. 再看 [report/project_report.md](report/project_report.md)

如果对方是准备继续开发的人：

1. [docs/HANDOFF.md](docs/HANDOFF.md)
2. [project_status.txt](project_status.txt)
3. [notes.txt](notes.txt)

## 使用与权利说明

当前仓库**未附带开源许可证**。

这意味着在 GitHub 上公开展示并不等于授权他人自由复用。若无额外授权说明，默认保留全部权利。  
如果他人希望复用、改写、转载或用于其他项目，请先联系作者获得明确许可。

## 当前状态

这个项目现在已经不是“半成品 baseline”，而是一个：

- 可运行
- 可展示
- 可交接
- 有清晰主结果

的小型 MARL 研究工程原型。
