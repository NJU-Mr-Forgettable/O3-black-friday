# 二号任务 · 价格响应建模

二号模型回答一个问题：给定每个 SKU 当天的折扣、以及同一二级类目其他 SKU 的折扣，需求相对“全原价”会变成多少倍。它不预测基线需求；基线由一号 `o3.demand` 给出（原价口径），三号把两者相乘后再做库存截断和预算优化。

## 运行

```powershell
# 开发批：拟合 + 对照公开真值
python scripts/run_elasticity.py `
  --data-dir "O3_inspect/O3_赢在黑五_资料包/开发自测包" `
  --out artifacts/elasticity/development.json `
  --tiers-out artifacts/elasticity/development-tiers.csv `
  --report artifacts/elasticity/development-report.json `
  --validate-dev

# 正式批：只用历史重新估计
python scripts/run_elasticity.py `
  --data-dir "O3_inspect/O3_赢在黑五_资料包/正式盲评包" `
  --out artifacts/elasticity/official.json `
  --tiers-out artifacts/elasticity/official-tiers.csv `
  --report artifacts/elasticity/official-report.json `
  --base-demand artifacts/demand/official.csv
```

`--base-demand` 只用来检查一号 CSV 的 `sku_id/date` 是否与二号模型对齐，并汇总原价总需求；它不参与拟合。模型参数见 `configs/elasticity.json`。

## 输出

- `--out`：参数 JSON，含 `sku_id/sub/cat/P0/cost/e/beta_sub/eta_sub/sat_cat/wn/m` 与诊断。
- `--tiers-out`：`sku_id,date,discount,multiplier`，每一行是“同类其他 SKU 都不打折”时的自身倍率，适合三号做初始化和快速查表。
- `--report`：拟合诊断；开发批再加公开真值验证。

三号正式求解请用参数 JSON 和 `PriceResponseModel.multiplier_matrix`，因为查表忽略了同类竞争：

```python
from o3.elasticity import PriceResponseModel

model = PriceResponseModel.load("artifacts/elasticity/official.json")
multiplier = model.multiplier_matrix(discounts)   # discounts: (1000, 7), 取值 0/0.1/0.2/0.3/0.5
expected = base_demand * multiplier               # base_demand 来自一号，原价口径
```

## 模型

对 SKU `i`、二级类目 `s`、第 `t` 天：

```text
x_i = -log(price_i / P0_i)            折扣超过 30% 后斜率降为 sat_c
D_s = Σ_{j∈s} wn_j · exp(beta_s · x_j)
xbar_s = Σ_{j∈s} wn_j · x_j

M_i = exp( (beta_s + e_i·m_t) · x_i
           - log D_s
           + eta_s · xbar_s )
```

- `e_i`：SKU 自身绝对价格弹性；
- `beta_s`：二级类目内相对价格分流（降价抢同类份额）；整类同降时抵消；
- `eta_s`：整类降价的类目总需求扩张；
- `sat_c`：深折扣饱和；
- `m_t`：黑五 7 天的敏感度日历；
- `wn_j`：二级类目内曝光权重。

无折扣时 `x=0, D=1, xbar=0`，`M=1`。该式与官方开发内核 `evaluation_core.py` 的需求公式逐项一致，不是近似。

## 识别

- **不用旧算法价格**：`price_test=0` 的折扣与热度、积压、缺货风险相关。开发包上旧价格与销量的相关是 **+0.41**，随机实验 `price_test=1` 是 **−0.19**；直接回归会得到反号弹性。
- **实验 1**：`price_test=1` 在 SKU 内随机调价。用 SKU 固定效应 + 二级类目×日固定效应，识别 `beta_s + e_i·m_t`。
- **实验 2**：`price_test=2` 整类同折扣一周。相对价格不变，`beta` 抵消；用二级类目×周固定效应做 treated/control 对照，识别 `e_i·m_t + eta_s`。
- **深折扣**：在 `log(0.7)` 处做折线回归。开发包网格搜索的最优结点正好是 30%，合并估计 `sat≈0.31`；因深折扣样本只占约 6%，估计向 0 衰减，最终 `sat_c` 用 75% 公开先验 + 25% 偏差校正后的类目估计。
- **SKU 异质性**：`e_i` 用分层 Poisson 回归。先验均值由一级类目、毛利率、`log(P0)`、常规转化率、平均曝光构造，先做弱收缩得到 `e_hat`，再以 `e_tau=0.4` 收缩。每个 SKU 只有约 13 个常规随机日，个体噪声无法完全消除。
- **聚合校准**：Poisson 共同斜率 `a_reg` 是 `beta+e_i` 的信息加权平均。用 `delta = a_reg - beta - Σw_i e_i/Σw_i` 平移 `e_i`，保证模型在统一折扣下的聚合弹性与历史一致；开发批 `e` 均值从 0.874 校准到 0.768。

## 参数来源

| 参数 | 来源 | 开发包真值 |
|---|---|---|
| `beta=1.299` | 开发包 31 个二级类目均值 | 1.299 |
| `eta=0.233` | 开发包均值；正式批 DiD 复核 0.240 | 0.233 |
| `sat_prior=0.385` | 开发包一级类目均值 | 0.389 |
| `e_mean=0.779` | 开发包 SKU 均值 | 0.779 |
| `m=(1.05,…,2.20)` | 公开黑五日历 | — |

`beta_s` 在单类目内不可分（整类同降时抵消），所以用全局均值；`eta_s` 同理。`m` 用历史事件/预热日独立验证：常规日反解 0.98、预热 1.11、11-11 峰值 2.32，与公开日历同形。

## 开发批验证

参数恢复（1000 SKU）：

| 指标 | 结果 |
|---|---:|
| `e_i` 相关 | 0.594 |
| `e_i` RMSE | 0.555（真值 sd 0.688） |
| `e_i` 偏差 | −0.010 |
| `sat` 均值 | 0.385（真值 0.389） |
| `beta` / `eta` | 1.299 / 0.233（真值 1.299 / 0.233） |

倍率曲面（每档 7000 个 SKU×日）：

| 策略 | log-RMSE | MAPE | GMV 预测/真值 |
|---|---:|---:|---:|
| 全 9 折 | 0.085 | 6.5% | +0.27% |
| 全 8 折 | 0.180 | 13.7% | +0.28% |
| 全 7 折 | 0.288 | 22.2% | −0.29% |
| 全 5 折 | 0.393 | 31.0% | −0.35% |
| 随机 SKU×日 | 0.235 | 15.8% | −0.07% |
| 随机类目整类 | 0.232 | 14.5% | +0.86% |

聚合 GMV 误差 <1%；SKU 级深折扣误差主要来自 `e_i` 的 Poisson 噪声和 `sat_c` 的类目差异。

## 与一号、三号的衔接

1. **一号**输出 `sku_id,date,mean,lower,upper`，`mean` 是原价口径的潜在需求。二号乘上 `multiplier_matrix` 即得折扣后的期望销量。不要重复应用一号内部的 `price_coefficient`：一号的价格校正只用于把历史销量换回原价口径，文档已注明后续定价由二号负责。
2. **三号**拿到 `(1000,7)` 的倍率后，乘以一号 `mean`，再按 `promo_stock` 做七天库存分配、按 661,600 预算和 5% 毛利约束求解。售罄 SKU 仍参与类目价格竞争，所以三号不要把它从 `D_s` 里删掉。
3. **四号**把 `run_demand.py` 和 `run_elasticity.py` 串进 `run_all`，用开发内核比较全原价、全 9 折、全 8 折、固定档和逐日策略；正式包只跑格式检查。

开发批端到端演示（一号 `mean` + 二号倍率 + 简单贪心，`reps=300`）：全 8 折基线 GMV 3,459,439、补贴 865,272（超预算）；演示方案 GMV 3,573,951、补贴 587,221，**+3.31%**，预算内。这个数只用于验证接口，不是三号的最终方案。

正式批的全 8 折在二号模型下补贴约 **935,926**，远超 661,600；全 9 折约 404,018，GMV 3,634,597，低于 8 折基线的 3,741,887。三号必须在 661,600 内做**选择性加深**，不能统一 8 折；二号给出的 `e_i`/类目分流正是用来挑“加深哪里”的。

## 风险

- `e_i` 个体排序 corr≈0.59：可以按弹性分档，但不要对单 SKU 的 50% 档做极端下注。
- `beta_s` 用全局均值：若正式批整体更高，会低估“抢份额”的收益；同类多 SKU 同时加深折扣时要保守。
- `sat_c` 类目估计噪声大：50% 档平均偏保守（低估深折扣收益），对预算/毛利更安全。
- `m_t` 用公开日历：正式批事件/预热日的相对斜率与开发批同形，但若日历改变，深折扣会被高估/低估。
- 模型不含库存截断：`base*M` 是未截断需求，三号必须自己做七天库存分配。
- 正式预算 661,600，不是开发包 735,100；判定上限 663,600，规划时留 ≥2,000–6,000 安全垫。
