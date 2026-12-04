# paper108 子集清单

> 由 `scripts/build_paper108_manifest.py` 从论文训练代码自动还原。
> 论文的 108 = 77 条训练（`files_3`）+ 31 条测试（双压缩）；
> Zenodo 共 123 条，多出的 15 条是训练代码未使用的文件。

- 全量：123
- paper108：108
- 未使用：15

## 计数

| tofu | split | condition | n |
|:---:|:---:|:---:|:---:|
| extrafirm | test | test | 10 |
| extrafirm | train | rate20 | 9 |
| extrafirm | train | rate40 | 8 |
| extrafirm | train | rate60 | 9 |
| firm | test | test | 11 |
| firm | train | rate20 | 8 |
| firm | train | rate40 | 8 |
| firm | train | rate60 | 9 |
| silken | test | test | 10 |
| silken | train | rate20 | 9 |
| silken | train | rate40 | 9 |
| silken | train | rate60 | 8 |

## 未使用的 15 条

| tofu | split | condition | specimen |
|:---:|:---:|:---:|:---:|
| extrafirm | train | rate20 | conf-compr_extrafirm_train_20pc_10 |
| extrafirm | train | rate40 | conf-compr_extrafirm_train_40pc_10 |
| extrafirm | train | rate40 | conf-compr_extrafirm_train_40pc_9 |
| extrafirm | train | rate60 | conf-compr_extrafirm_train_60pc_10 |
| firm | train | rate20 | conf-compr_firm_train_20pc_10 |
| firm | train | rate20 | conf-compr_firm_train_20pc_11 |
| firm | train | rate20 | conf-compr_firm_train_20pc_9 |
| firm | train | rate40 | conf-compr_firm_train_40pc_10 |
| firm | train | rate40 | conf-compr_firm_train_40pc_9 |
| firm | train | rate60 | conf-compr_firm_train_60pc_10 |
| firm | train | rate60 | conf-compr_firm_train_60pc_11 |
| silken | train | rate20 | conf-compr_silken_train_20pc_10 |
| silken | train | rate40 | conf-compr_silken_train_40pc_10 |
| silken | train | rate60 | conf-compr_silken_train_60pc_10 |
| silken | train | rate60 | conf-compr_silken_train_60pc_9 |

## 使用方式

后续 `discover_curves(..., manifest=...)` 只保留 `paper108=1` 的行；
原始文件不删除，15 条未使用文件保留作敏感性/失败分析。

复现：`python scripts/build_paper108_manifest.py`
