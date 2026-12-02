# 四人协作规范

## 长期分支

- `main`：始终可运行、可复现。
- 不建立长期个人分支；每个 Issue 单独建立短期功能分支。

推荐分支名：

- `feat/base-demand`
- `feat/price-elasticity`
- `feat/optimizer`
- `chore/evaluation-pipeline`
- `fix/<问题简称>`

## 开发流程

```text
Issue → 从 main 建分支 → 小步提交 → 本地测试 → Pull Request → 同伴评审 → 合并
```

提交信息使用简短前缀：

- `feat:` 新能力
- `fix:` 修复
- `test:` 测试
- `docs:` 文档
- `chore:` 工程维护

## 模块接口

1. `demand.py` 输出 SKU × 日期的基础需求及不确定性。
2. `elasticity.py` 输出折扣和类目价格组合对应的需求倍率。
3. `optimize.py` 组合前两者，在毛利、库存与预算约束下生成折扣矩阵。
4. `pipeline.py` 负责数据加载、模型调用、CSV 导出和复现入口。

模块之间通过明确的数据结构连接，不从其他成员的 notebook 中直接读取临时变量。

## 实验记录

每个正式比较实验都在 `experiments/results.csv` 新增一行，必须填写：

- 实验时间及负责人
- Git commit
- 模型/策略名称
- 随机种子与流量倍率
- GMV、补贴、得分
- 输出文件及备注

探索性输出、模型文件和大体积 JSON 放入被忽略的 `artifacts/`。

## 合并验收

- `python -m unittest discover -s tests -v` 通过。
- 不能改写官方原始数据或官方评测器。
- 新增参数进入 `configs/`，不散落在 notebook 中。
- 随机过程显式指定种子。
- 输出路径不能覆盖输入文件。
- 最终 CSV 必须使用正式包的 `check_submission.py` 检查。

