# 数据卡：Zenodo 16993236（iCANN tofu，all）

> 本文件由 `scripts/audit_data.py` 自动生成；修改脚本后请重新生成，不要手改数字。
> 生成时间（UTC）：2026-11-27T09:55:21.892142+00:00

## 1. 来源

- 论文：Boes, Simon, Holthusen, Kuhl, *The mechanics and physics of tofu*, J. Mech. Phys. Solids 213 (2026) 106632.
- 数据：Zenodo [10.5281/zenodo.16993236](https://doi.org/10.5281/zenodo.16993236)，CC-BY-4.0。
- 实验：8 mm 直径 × 10 mm 高圆柱，侧向约束压缩；三压缩（20/40/60%/s）与双压缩（30→50%/s）测试。

## 2. 文件与计数

共 **123** 条曲线。

| tofu | split | condition | n |
|:---:|:---:|:---:|:---:|
| extrafirm | test | test | 10 |
| extrafirm | train | rate20 | 10 |
| extrafirm | train | rate40 | 10 |
| extrafirm | train | rate60 | 10 |
| firm | test | test | 11 |
| firm | train | rate20 | 11 |
| firm | train | rate40 | 10 |
| firm | train | rate60 | 11 |
| silken | test | test | 10 |
| silken | train | rate20 | 10 |
| silken | train | rate40 | 10 |
| silken | train | rate60 | 10 |

> 本卡为 **全量 123 条**。论文实际使用 108 条；paper108 子集见 [paper108_manifest.md](paper108_manifest.md)。

> 论文正文写 108 个样本；Zenodo 实际文件数为 123。已从训练代码还原 **paper108 = 77 条 train（files_3）+ 31 条 test = 108**，多出的 15 条训练文件见 [paper108_manifest.md](paper108_manifest.md)。原始文件不删除；后续 loader 按 manifest 过滤，等价于“只用 108 条”。

## 3. 列与单位

| 原始列 | 用途 | 单位 |
|:---:|:---:|:---:|
| Time (s) | 时间 | s |
| Normal force (N) | 轴向力 | N（原始数据压缩为正；内部按 D2=B 换算为压缩负） |
| Gap (um) | 上下压头间距 | µm |
| Encoder / Torque / Marker | 设备内部信号 | 本阶段不使用 |

原始文件行尾多一个 tab，最后一列为空；读取时按“全 NaN 列”删除。

## 4. 处理公式

对每条曲线：

```text
g0 = median(gap[:10])          # 初始 gap，降低首样本噪声
λ  = g / g0
A0 = π (D/2)^2, D = 8 mm
S  = -F / (A0 · λ)             # D2=B：压缩为负；N/mm²=MPa，×1000 转 kPa
```

压缩时原始 `F > 0`（Zenodo 数据约定），按 **D2=B** 内部乘 -1，得到 `S < 0`，与论文图 9/10 和正文 -3.74/-18.91/-42.84 kPa 一致。后续拟合、绘图、报告全部使用压缩为负。

## 5. 质量审计

flagged 曲线：**13 / 123**

- `outlier_stress`: 12 条
- `time_gap`: 1 条

标志含义：`short` 样本过少；`dropped_rows` 读取时丢弃了非有限/重复行；`nan` 存在非有限值；`nonmonotonic_time` 时间不单调；`time_gap` 时间戳断裂；`initial_force_high` 初始接触力超过 0.1 N；`over_compressed` λ<0.55；`stretch_high` λ>1.05；`nonpositive_gap` gap≤0；`outlier_stress` 峰值 abs(P) 超过同类中位数 3 倍。

## 6. 范围

| tofu | n | λ_min | λ_max | max abs(P) (kPa) | 时长中位数 (s) | 加载速率中位数 (1/s) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| extrafirm | 40 | 0.662 | 1.000 | 402.06 | 14.30 | 0.216 |
| firm | 43 | 0.667 | 1.000 | 369.55 | 14.40 | 0.193 |
| silken | 40 | 0.655 | 1.000 | 46.12 | 13.34 | 0.226 |

### 6.1 分类型 / 条件

| tofu | condition | n | median abs(P) (kPa) | mean abs(P) (kPa) | max abs(P) (kPa) | 加载速率中位数 (1/s) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| extrafirm | rate20 | 10 | 49.77 | 53.59 | 115.72 | 0.192 |
| extrafirm | rate40 | 10 | 31.65 | 83.42 | 402.06 | 0.253 |
| extrafirm | rate60 | 10 | 42.38 | 51.27 | 156.91 | 0.241 |
| extrafirm | test | 10 | 30.40 | 43.98 | 167.39 | 0.169 |
| firm | rate20 | 11 | 24.87 | 97.40 | 369.55 | 0.192 |
| firm | rate40 | 10 | 21.19 | 29.69 | 85.68 | 0.255 |
| firm | rate60 | 11 | 24.50 | 34.47 | 143.76 | 0.243 |
| firm | test | 11 | 29.55 | 33.24 | 82.12 | 0.174 |
| silken | rate20 | 10 | 5.13 | 9.37 | 46.12 | 0.192 |
| silken | rate40 | 10 | 6.69 | 6.84 | 9.14 | 0.257 |
| silken | rate60 | 10 | 8.28 | 7.91 | 9.05 | 0.241 |
| silken | test | 10 | 9.43 | 8.99 | 12.25 | 0.168 |

> 标称速率是 20/40/60%/s，平滑后实测中位数约 **0.19 / 0.25 / 0.24 1/s**：高速段设备明显饱和，`rate40`/`rate60` 不能当作真实 0.4/0.6 使用。P1 做率相关标定时要用实测速率，或按加载段分段拟合。

### 6.2 离群曲线

阈值：峰值 abs(P) > 同类中位数 × `outlier_factor`（默认 3.0）。这些曲线**不直接删除**，在拟合/评估时作为敏感性分析保留；是否排除需在 P0 评审确认。

| tofu | condition | specimen | peak abs(P) (kPa) | 同类中位数倍数 |
|:---:|:---:|:---:|:---:|:---:|
| firm | rate20 | conf-compr_firm_train_20pc_10 | 369.55 | 15.08× |
| extrafirm | rate40 | conf-compr_extrafirm_train_40pc_5 | 402.06 | 11.79× |
| firm | rate20 | conf-compr_firm_train_20pc_1 | 269.81 | 11.01× |
| firm | rate20 | conf-compr_firm_train_20pc_11 | 261.20 | 10.66× |
| extrafirm | rate40 | conf-compr_extrafirm_train_40pc_1 | 232.51 | 6.82× |
| silken | rate20 | conf-compr_silken_train_20pc_2 | 46.12 | 6.54× |
| firm | rate60 | conf-compr_firm_train_60pc_3 | 143.76 | 5.87× |
| extrafirm | test | conf-compr_extrafirm_test_30-50pc_3 | 167.39 | 4.91× |
| extrafirm | rate60 | conf-compr_extrafirm_train_60pc_3 | 156.91 | 4.60× |
| firm | rate40 | conf-compr_firm_train_40pc_2 | 85.68 | 3.50× |
| extrafirm | rate20 | conf-compr_extrafirm_train_20pc_5 | 115.72 | 3.39× |
| firm | test | conf-compr_firm_test_30-50pc_5 | 82.12 | 3.35× |

论文报告的 60%/s 平均峰值应力：silken 3.74±0.86 kPa、firm 18.91±5.50 kPa、extrafirm 42.84±16.22 kPa。本表是数据集统计，不是同条件均值；目前 silken 明显高于论文值、extrafirm 较接近，P1 需要先核对**符号/面积/传感器标定/样本筛选**，不能直接拿去做定量对比。

## 7. 使用限制（重要）

1. **只有圆柱约束压缩**：侧向约束、以轴向/体积响应为主；方块自由压缩、压痕、双指夹持都是**外推**。
2. **没有方块/抓取实验数据**：方块结果必须与圆柱实验锚定结果分栏报告，不能声称实验验证。
3. **没有真机数据**：V2 全物理复核是 sim-to-sim；V3 真机协议另行设计（见技术路线）。
4. **测试集仍是约束压缩**：test 只验证加载路径/速率外推，不验证几何外推。
5. **试样数 vs 文件数**：123 个文件不一定等于 123 个独立试样；正式划分前需按文件名/试验批次核对。

## 8. 复现

```bash
python scripts/audit_data.py --config configs/data/zenodo.yaml
```

输出：

- `artifacts/p0/data_audit.json`
- `artifacts/p0/curve_summary.csv`
- `artifacts/p0/figures/curves_overview.png`
- `artifacts/p0/figures/peak_stress_by_type.png`
