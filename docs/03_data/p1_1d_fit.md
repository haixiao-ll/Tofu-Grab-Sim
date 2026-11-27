# P1-B v1：1D 率相关超弹包络

> 目标：给 MuJoCo 一个可标定的豆腐轴向材料卡。paper108 只提供约束压缩，
> 所以这里只建轴向 `s(ε, rate)`；方块/夹持仍按 V1 外推。
>
> 结论：**率相关包络可用**（12 个 condition 中 9 个 R²≥0.80），但卸载滞后、
> 循环软化没有建模；MuJoCo 端用阻尼 + 域随机化近似，完整 iCANN 留到 P4。

## 1. 为什么不是单一 Maxwell

先试了 `s_eq + 2/3 支 Maxwell`（`scripts/fit_1d_viscoelastic.py`）：

| tofu | 全曲线 R² | 问题 |
|---|---:|---|
| silken | 0.71 | Maxwell 支 g→0，退化成纯弹性 |
| firm | 0.85 | 同上；只能拟合平均加载 |
| extrafirm | 0.43 | 加/卸载滞后太大，线性 Maxwell 表达不了 |

根因：豆腐的加载/卸载不是线性粘弹，存在明显塑性/损伤/孔隙效应；单套
`s_eq + Prony` 在试样间差异和循环软化面前不够。

## 2. v1 模型：按 condition 的率相关包络

对每个 tofu、每个 condition：

1. 选峰值最接近该类中位数的**代表试样**；
2. 取**首次加载段**（`ε` 从 0 到第一个峰值，`ε>0.02`）；
3. 拟合 `s(ε) = a1 ε + a2 ε² + a3 ε³`（`s = -S`，压缩为正）。

参数卡：[`configs/material/tofu_1d_envelope.yaml`](../configs/material/tofu_1d_envelope.yaml)。

| tofu | condition | R² | 峰值 s (kPa) |
|---|---|---:|---:|
| silken | rate20 | 0.949 | 4.33 |
| silken | rate40 | 0.954 | 3.68 |
| silken | rate60 | 0.972 | 3.56 |
| silken | test | 0.868 | 5.42 |
| firm | rate20 | 0.896 | 23.20 |
| firm | rate40 | 0.818 | 20.51 |
| firm | rate60 | 0.908 | 20.24 |
| firm | test | 0.651 | 27.19 |
| extrafirm | rate20 | 0.804 | 46.42 |
| extrafirm | rate40 | 0.827 | 28.24 |
| extrafirm | rate60 | 0.721 | 37.19 |
| extrafirm | test | 0.780 | 27.93 |

代表曲线图：`artifacts/p1/figures/envelope_*.png`。

## 3. 怎么映射到 MuJoCo

MuJoCo 3D flex 用 Saint Venant–Kirchhoff（`<flexcomp><elasticity young poisson damping/>`），
没有率相关/塑性。P1 的映射策略：

- `young`：由每个 condition 的 `a1` 换算（约束压缩轴向刚度 → 等效 E，需标定）；
- `poisson`：先取 0.45–0.49（近不可压），用横向约束反力校核；
- `damping`：用卸载/保持段的能量耗散标定；
- `yield`（可选）：MuJoCo flex 支持 yield，可近似循环软化；
- 域随机化：试样间峰值离散 2–3×，用 `young`/`damping` 的范围覆盖。

## 4. 已知限制

1. **只拟合首次加载**：卸载、保持、三循环软化未建模；抓取安全力窗口主要看加载，可接受。
2. **试样间差异大**：同一 condition 的峰值可差 2–3×；材料卡是中位试样，不是全体。
3. **约束压缩 → 自由压缩/方块仍是外推**：报告必须分栏。
4. **G1 未完全达标**：12 个 condition 中 9 个 R²≥0.80；firm test、extrafirm rate60/test 低于 0.80。
5. **完整 iCANN 未对齐**：pkl 权重有 per-tofu 归一化（见 [icann_reimplementation.md](icann_reimplementation.md)），P1 不追 3D 复刻。

## 5. 复现

```bash
python scripts/fit_1d_envelope.py
```

输出：

- `configs/material/tofu_1d_envelope.yaml`
- `artifacts/p1/envelope_metrics.json`
- `artifacts/p1/figures/envelope_silken.png` 等

## 6. 下一步

搭 MuJoCo 圆柱约束压缩场景（`direct` tet 网格 + 刚性腔体 + 上下压头），
用本包络标定 `young/poisson/damping`，做 8/12/16 单元收敛；通过后进入 P2。
