# Mini-MAPPO

Mini-MAPPO 是一个基于 PyTorch 的多智能体强化学习工程原型，围绕离散动作协作环境中的三类方法实现与对比展开：

- `IPPO`
- `MAPPO`
- `MAPPO+`

项目目标是提供一条完整、可复现的训练与评估流程，而不是只给出单个算法脚本。仓库包含环境封装、模型定义、PPO 更新逻辑、实验脚本、日志输出、checkpoint 管理和结果汇总。

## 方法概览

### IPPO

共享 actor，critic 基于局部观测。

### MAPPO

共享 actor，critic 基于全局状态，训练时使用 centralized critic。

### MAPPO+

在 MAPPO 基础上加入三项稳定化改动：

- 正交初始化
- 线性学习率退火
- value normalization

## 当前主实验结果

主实验：

- `ippo_vs_mappo_vs_mappo_plus_v1_300u_5s`
- `300 updates`
- `5 seeds`
- `RTX 4060 / CUDA`

| Algorithm | Mean Final Eval Return | Std Over Seeds |
| --- | --- | --- |
| IPPO | -29.88 | 1.69 |
| MAPPO | -27.47 | 4.04 |
| MAPPO+ | -25.11 | 2.24 |

对应关系如下：

- `MAPPO` 相比 `IPPO` 平均提升约 `2.41`
- `MAPPO+` 相比 `MAPPO` 平均提升约 `2.36`
- `MAPPO+` 相比 `IPPO` 平均提升约 `4.77`

主结果图：

![Final Evaluation Comparison](report/assets/ippo_vs_mappo_vs_mappo_plus_v1_300u_5s_final_eval_compare.png)

![Training Curve Comparison](report/assets/ippo_vs_mappo_vs_mappo_plus_v1_300u_5s_episode_return_compare.png)

结果文件：

- [summary.csv](report/assets/ippo_vs_mappo_vs_mappo_plus_v1_300u_5s_summary.csv)
- [aggregate_summary.csv](report/assets/ippo_vs_mappo_vs_mappo_plus_v1_300u_5s_aggregate_summary.csv)
- [episode_return_compare.png](report/assets/ippo_vs_mappo_vs_mappo_plus_v1_300u_5s_episode_return_compare.png)
- [final_eval_compare.png](report/assets/ippo_vs_mappo_vs_mappo_plus_v1_300u_5s_final_eval_compare.png)

补充展示文档：

- [SHOWCASE.md](SHOWCASE.md)

## 项目结构

```text
mini-mappo/
├─ main.py
├─ train.py
├─ evaluate.py
├─ run_experiments.py
├─ requirements.txt
├─ requirements-cpu.txt
├─ requirements-gpu-cu128.txt
├─ README.md
├─ SHOWCASE.md
├─ notes.txt
├─ project_status.txt
├─ configs/
│  ├─ default.yaml
│  ├─ ippo.yaml
│  ├─ mappo.yaml
│  └─ mappo_plus.yaml
├─ algorithms/
├─ envs/
├─ models/
├─ runners/
├─ utils/
├─ outputs/
│  ├─ runs/
│  └─ experiments/
└─ report/
   └─ assets/
```

## 环境准备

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

当前仓库已验证的组合：

- `Python 3.12`
- `torch 2.10.0+cu128`
- `NVIDIA GeForce RTX 4060 Laptop GPU`

## 使用方法

### 训练

IPPO：

```powershell
python train.py --config configs/ippo.yaml --device cuda
```

MAPPO：

```powershell
python train.py --config configs/mappo.yaml --device cuda
```

MAPPO+：

```powershell
python train.py --config configs/mappo_plus.yaml --device cuda
```

### 评估

```powershell
python evaluate.py --config configs/mappo_plus.yaml --checkpoint outputs/runs/mappo_plus/seed_42/mappo_plus_smoke_20u_seed42/checkpoints/latest.pt --device cuda --episodes 4
```

### 主实验

```powershell
python run_experiments.py --algorithms ippo mappo mappo_plus --seeds 42 43 44 45 46 --total-updates 300 --eval-episodes 10 --device cuda --experiment-name ippo_vs_mappo_vs_mappo_plus_v1_300u_5s
```

## 输出内容

单次训练结果：

```text
outputs/runs/<algo>/seed_<seed>/<run_name>/
├─ logs/
├─ curves/
└─ checkpoints/
```

实验结果：

```text
outputs/experiments/<experiment_name>/
├─ summary.csv
├─ aggregate_summary.csv
├─ episode_return_compare.png
└─ final_eval_compare.png
```

## 说明

当前仓库未附带开源许可证。若无额外授权说明，默认保留全部权利。
