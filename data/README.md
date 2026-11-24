# 数据目录

官方数据不进入 Git 仓库。每名队员在本地放置同一份资料包：

```text
data/raw/O3_赢在黑五_资料包/
├─ 使用说明.md
├─ 开发自测包/
│  ├─ history.csv
│  ├─ promo_skus.csv
│  ├─ constraints.json
│  └─ ...
└─ 正式盲评包/
   ├─ history.csv
   ├─ promo_skus.csv
   ├─ constraints.json
   └─ ...
```

`data/raw/` 已被 `.gitignore` 排除。不要修改官方文件；所有衍生特征、模型和评测结果写入 `artifacts/`。

当前仓库所在电脑还保留了一份解压副本：

```text
O3_inspect/O3_赢在黑五_资料包/
```

脚本统一接受 `--data-root` 或 `--data-dir`，因此无需把本地绝对路径写进代码。

