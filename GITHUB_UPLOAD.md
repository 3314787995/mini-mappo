# GitHub Upload Guide

这份说明是专门给当前仓库准备的，目标是把这个项目整理成适合上传到 GitHub 的版本。

## 当前仓库已经帮你整理好的部分

目前仓库已经完成了这些 GitHub 化整理：

- `README.md` 已改成 GitHub 相对链接
- `SHOWCASE.md` 已改成 GitHub 相对链接
- `docs/HANDOFF.md` 已改成 GitHub 相对链接
- `report/project_report.md` 已改成 GitHub 相对链接
- 主实验结果图和汇总文件已经单独复制到 `report/assets/`
- `outputs/` 仍然保持忽略，不会把所有训练产物和 checkpoint 一起上传

当前最适合在 GitHub 展示的主结果文件是：

- `report/assets/ippo_vs_mappo_vs_mappo_plus_v1_300u_5s_summary.csv`
- `report/assets/ippo_vs_mappo_vs_mappo_plus_v1_300u_5s_aggregate_summary.csv`
- `report/assets/ippo_vs_mappo_vs_mappo_plus_v1_300u_5s_episode_return_compare.png`
- `report/assets/ippo_vs_mappo_vs_mappo_plus_v1_300u_5s_final_eval_compare.png`

## 上传前建议再做的一件事

仓库里目前还没有 `LICENSE`。如果你准备公开发布，建议你自己决定许可证类型后再补上。

常见选择：

- `MIT`：最宽松，最常见
- `Apache-2.0`：更正式一些，也很常见
- 暂时不加：默认不是开源授权，只适合先展示，不适合明确开放复用

如果你不确定，最稳妥的常见选择通常是 `MIT`，但这一步最好由你自己确认。

## 当前仓库要上传时最关键的注意点

1. 不要把整个 `outputs/runs/` 和 `outputs/experiments/` 一起传上去
- 里面有大量训练产物和 checkpoint
- 这会让仓库体积变大，也不利于展示

2. 不要把 `.idea/` 传上去
- 这是本地 IDE 配置
- 对 GitHub 协作价值不大

3. 现在推荐展示的结果都已经被复制到了 `report/assets/`
- 所以 GitHub 上不需要依赖 `outputs/` 才能看结果

## 推荐上传流程

### 第一步：把 `.idea` 从暂存区移掉

如果你看到 `git status` 里 `.idea/` 还在 staged，先运行：

```powershell
git rm -r --cached .idea
```

这不会删除你本地 `.idea` 文件，只是让它不再进入提交。

### 第二步：检查状态

```powershell
git status
```

你理想中应该看到：

- `.idea/` 不再准备提交
- 代码、文档、配置、`report/assets/` 准备提交
- `outputs/` 下的大量实验目录仍然被忽略

### 第三步：创建 GitHub 空仓库

在 GitHub 网站上：

1. 新建仓库
2. 仓库名建议直接用 `mini-mappo`
3. 建议先创建空仓库
4. 不要额外勾选自动生成 `README`、`.gitignore`、`LICENSE`

## 第四步：第一次提交

```powershell
git add .
git commit -m "Initial commit: Mini-MAPPO three-stage MARL prototype"
```

### 第五步：把默认分支改成 main

```powershell
git branch -M main
```

### 第六步：绑定远程仓库

把下面的地址换成你自己的 GitHub 仓库地址：

```powershell
git remote add origin https://github.com/<your-username>/mini-mappo.git
```

### 第七步：推送

```powershell
git push -u origin main
```

## 上传后 GitHub 首页最适合别人怎么读

推荐访问顺序：

1. `README.md`
2. `SHOWCASE.md`
3. `report/project_report.md`
4. `docs/HANDOFF.md`

如果对方只看 1 分钟：

- 先看 `README.md`
- 再看 `SHOWCASE.md`

如果对方想看结果：

- 直接看 `report/assets/` 下的主结果图和汇总文件

## 推荐的仓库展示口径

如果你要在 GitHub 仓库简介里写一句话，推荐写成：

“A small but complete MARL research-engineering prototype that evolves from IPPO to MAPPO and MAPPO+, with reproducible multi-seed experiments, evaluation, plotting, checkpoints, and handoff docs.”

## 当前主结果一句话总结

当前主实验 `300 updates × 5 seeds` 的统一三算法结果已经形成清晰层级：

## `IPPO < MAPPO < MAPPO+`

这也是最适合放在 GitHub 仓库首页和展示说明里的核心结论。
