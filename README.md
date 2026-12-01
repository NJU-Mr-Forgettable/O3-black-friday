# O3 · 赢在黑五

SHEIN 黑五商品智能定价比赛的团队协作仓库。目标是在合法折扣、最低毛利率、七天共享库存和补贴预算约束下，为 1,000 个 SKU 生成七天折扣方案并最大化 GMV。

本仓库只保存代码、配置、实验记录和经过评审的候选提交。官方数据包保持只读，不提交到 GitHub。

## 团队分工

| 工作线 | 主要模块 | 负责人职责 |
|---|---|---|
| 基础需求预测 | `src/o3/demand.py` | 估计无促销需求、七天流量、预热及热度延续 |
| 价格响应建模 | `src/o3/elasticity.py` | 利用 `price_test=1/2` 估计弹性和类目竞争 |
| 定价优化 | `src/o3/optimize.py` | 五档折扣、库存、毛利和预算约束下求解 |
| 评测与集成 | `src/o3/pipeline.py`、`scripts/` | 压力测试、提交检查、一键运行和复现 |

## 目录结构

```text
configs/       固定参数和团队配置
data/          数据放置说明；原始数据不会进入 Git
docs/          协作规范和设计说明
experiments/   可复现的实验索引
notebooks/     探索性分析
scripts/       面向队员的命令行入口
src/o3/        可复用的核心代码
submissions/   经过评审的候选提交
tests/         自动测试
```

## 环境准备

推荐 Python 3.12；项目兼容 Python 3.10 及以上版本。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
```

## 放置官方数据

将赛事压缩包解压后保持如下结构：

```text
data/raw/O3_赢在黑五_资料包/
├─ 开发自测包/
└─ 正式盲评包/
```

也可以直接使用当前本地的 `O3_inspect/O3_赢在黑五_资料包/`，通过 `--data-root` 指定路径。详情见 [`data/README.md`](data/README.md)。

## 快速开始

检查数据包：

```powershell
python scripts/inspect_data.py --data-root "O3_inspect/O3_赢在黑五_资料包"
```

生成开发批全原价安全方案：

```powershell
python scripts/run_baseline.py `
  --data-dir "O3_inspect/O3_赢在黑五_资料包/开发自测包" `
  --safe `
  --out submissions/dev_safe.csv
```

生成正式批合法的全八折基线（毛利不足时自动退到较浅档位）：

```powershell
python scripts/run_baseline.py `
  --data-dir "O3_inspect/O3_赢在黑五_资料包/正式盲评包" `
  --out submissions/official_baseline.csv
```

使用官方脚本检查候选文件：

```powershell
python scripts/check_with_official.py `
  submissions/official_baseline.csv `
  --data-dir "O3_inspect/O3_赢在黑五_资料包/正式盲评包"
```

一号任务的基础需求模型已可运行，见[运行命令与结果说明](docs/demand_model.md)。

二号任务的价格响应模型（随机实验因果估计、SKU 弹性、类目分流、深折扣饱和）也已可运行：

```powershell
python scripts/run_elasticity.py `
  --data-dir "O3_inspect/O3_赢在黑五_资料包/开发自测包" `
  --out artifacts/elasticity/development.json `
  --tiers-out artifacts/elasticity/development-tiers.csv `
  --report artifacts/elasticity/development-report.json `
  --validate-dev

python scripts/run_elasticity.py `
  --data-dir "O3_inspect/O3_赢在黑五_资料包/正式盲评包" `
  --out artifacts/elasticity/official.json `
  --tiers-out artifacts/elasticity/official-tiers.csv `
  --report artifacts/elasticity/official-report.json `
  --base-demand artifacts/demand/official.csv
```

三号用 `PriceResponseModel.load("artifacts/elasticity/official.json").multiplier_matrix(discounts)` 把一号的原价需求换算成折扣后需求。方法与验证见[价格响应模型说明](docs/elasticity_model.md)。

运行测试：

```powershell
python -m unittest discover -s tests -v
```

## 协作流程

1. 从最新 `main` 创建功能分支，例如 `feat/base-demand`。
2. 每个任务对应一个 Issue；每次合并对应一个 Pull Request。
3. PR 至少由另一名队员检查；任何人不直接向 `main` 推送开发代码。
4. 每次实验记录 Git 提交号、模型、随机种子、GMV、补贴和得分。
5. 最终提交必须从干净环境一键生成，并通过正式包的官方检查器。

完整规范见 [`docs/team_workflow.md`](docs/team_workflow.md)。

## 关键约束

- 合法折扣：`0 / 10% / 20% / 30% / 50%`。
- 任一天毛利率低于 5%，对应 SKU 七天计分 GMV 清零。
- 正式批名义补贴预算为 661,600，评测容差为 2,000。
- 七天共享库存且无补货；售罄 SKU 仍参与类目价格竞争。
- 正式包没有需求参数、种子和试分反馈，必须从正式历史重新估计。

