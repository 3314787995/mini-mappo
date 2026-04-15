# Showcase

## Experiment Setup

主展示实验使用同一环境、同一设备和统一超参数基线，对三种方法进行比较：

- Environment: `simple_spread_v3` style cooperative navigation
- Action space: discrete
- Seeds: `42 43 44 45 46`
- Training length: `300 updates`
- Device: `CUDA`

对比方法：

- `IPPO`
- `MAPPO`
- `MAPPO+`

其中 `MAPPO+` 相比 `MAPPO` 仅增加以下稳定化改动：

- orthogonal initialization
- linear learning-rate annealing
- value normalization

## Main Result

| Algorithm | Mean Final Eval Return | Std Over Seeds |
| --- | --- | --- |
| IPPO | -29.88 | 1.69 |
| MAPPO | -27.47 | 4.04 |
| MAPPO+ | -25.11 | 2.24 |

差值：

- `MAPPO - IPPO ≈ +2.41`
- `MAPPO+ - MAPPO ≈ +2.36`
- `MAPPO+ - IPPO ≈ +4.77`

结果排序：

## `IPPO < MAPPO < MAPPO+`

## Figures

### Final Evaluation Comparison

![Final Evaluation Comparison](report/assets/ippo_vs_mappo_vs_mappo_plus_v1_300u_5s_final_eval_compare.png)

### Training Curve Comparison

![Training Curve Comparison](report/assets/ippo_vs_mappo_vs_mappo_plus_v1_300u_5s_episode_return_compare.png)

## Files

- [summary.csv](report/assets/ippo_vs_mappo_vs_mappo_plus_v1_300u_5s_summary.csv)
- [aggregate_summary.csv](report/assets/ippo_vs_mappo_vs_mappo_plus_v1_300u_5s_aggregate_summary.csv)
- [episode_return_compare.png](report/assets/ippo_vs_mappo_vs_mappo_plus_v1_300u_5s_episode_return_compare.png)
- [final_eval_compare.png](report/assets/ippo_vs_mappo_vs_mappo_plus_v1_300u_5s_final_eval_compare.png)

## Reproduction

```powershell
python run_experiments.py --algorithms ippo mappo mappo_plus --seeds 42 43 44 45 46 --total-updates 300 --eval-episodes 10 --device cuda --experiment-name ippo_vs_mappo_vs_mappo_plus_v1_300u_5s
```

## Notes

- 历史 `IPPO vs MAPPO` baseline 结果已经保留在仓库的实验资产中，但当前展示以三阶段主实验为准。
- 当前文档仅保留与仓库首页展示直接相关的内容。
