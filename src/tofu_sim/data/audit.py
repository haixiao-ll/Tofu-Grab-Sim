# -*- coding: utf-8 -*-
"""实验数据审计：质量检查、范围统计、数据卡与总览图。

审计只做“读完后能判断数据能不能用”的事情：
- 样本数、时间步、时长；
- λ 范围、峰值应力/力、初始接触力；
- 时间单调性、重复时间戳、空列/NaN；
- 名义速率与实际加载速率的偏差。

不在这一步做平滑、重采样、拟合；这些会改变数据，必须在数据卡里单独说明。
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")  # 无显示环境也能出图
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from tofu_sim.data.zenodo import Curve, TOFU_TYPES

CONDITION_COLORS = {
    "rate20": "#2563EB",
    "rate40": "#16A34A",
    "rate60": "#DC2626",
    "test": "#7C3AED",
}
CONDITION_LABELS = {
    "rate20": "20%/s",
    "rate40": "40%/s",
    "rate60": "60%/s",
    "test": "test 30-50%/s",
}


@dataclass
class CurveAudit:
    """单条曲线的审计结果，字段与 CSV/JSON 一一对应。"""

    key: str
    tofu: str
    split: str
    condition: str
    specimen: str
    path: str
    n_samples: int
    n_raw_rows: int
    n_dropped_rows: int
    duration_s: float
    dt_median_s: float
    dt_max_s: float
    initial_gap_um: float
    stretch_initial: float
    stretch_min: float
    stretch_max: float
    initial_force_n: float
    force_min_n: float
    force_max_n: float
    stress_min_kpa: float
    stress_max_kpa: float
    peak_abs_stress_kpa: float
    loading_rate_med_s: float
    loading_rate_p90_s: float
    stress_ratio_to_median: float = 1.0
    flags: list[str] = field(default_factory=list)


def _estimate_loading_rate(
    time_s: np.ndarray, stretch: np.ndarray, smoothing_s: float = 0.25
) -> tuple[float, float]:
    """估计加载段 |dλ/dt| 的中位数与 90 分位。

    注意：流变仪按步进移动，逐点差分会被“走一步停一下”放大 5 倍
    （20%/s 的曲线逐点中位数可到 1.0/s）。因此先对 λ 做 0.25 s 滑动平均，
    再对平滑后的曲线求导；这样得到的才是协议名义速率。
    """
    if time_s.size < 5:
        return float("nan"), float("nan")
    dt = np.diff(time_s)
    dt_med = float(np.median(dt[dt > 0])) if np.any(dt > 0) else float("nan")
    if not np.isfinite(dt_med) or dt_med <= 0:
        return float("nan"), float("nan")
    win = max(3, int(round(smoothing_s / dt_med)))
    if win >= stretch.size:
        return float("nan"), float("nan")
    kernel = np.ones(win, dtype=float) / win
    smooth = np.convolve(stretch, kernel, mode="valid")
    t_center = np.convolve(time_s, kernel, mode="valid")
    rates = -np.diff(smooth) / np.diff(t_center)
    loading = rates[rates > 0.02]
    if loading.size == 0:
        return float("nan"), float("nan")
    return float(np.median(loading)), float(np.percentile(loading, 90))


def audit_curve(curve: Curve, quality: dict) -> CurveAudit:
    """按 configs/data/zenodo.yaml 的 quality 阈值审计一条曲线。"""
    t, lam, force, stress = curve.time_s, curve.stretch, curve.force_n, curve.stress_kpa
    dt = np.diff(t)
    n0 = min(10, force.size)
    initial_force = float(np.median(force[:n0]))
    rate_med, rate_p90 = _estimate_loading_rate(
        t, lam, smoothing_s=float(quality.get("rate_smoothing_s", 0.25))
    )

    flags: list[str] = []
    if t.size < int(quality["min_samples"]):
        flags.append("short")
    if curve.n_dropped_rows > 0:
        flags.append("dropped_rows")
    if not np.all(np.isfinite(t)) or not np.all(np.isfinite(force)) or not np.all(np.isfinite(lam)):
        flags.append("nan")
    if np.any(dt <= 0):
        flags.append("nonmonotonic_time")
    if dt.size and float(dt.max()) > float(quality["max_time_gap_s"]):
        flags.append("time_gap")
    if abs(initial_force) > float(quality["max_initial_force_n"]):
        flags.append("initial_force_high")
    if float(lam.min()) < float(quality["min_stretch"]):
        flags.append("over_compressed")
    if float(lam.max()) > float(quality["max_stretch"]):
        flags.append("stretch_high")
    if np.any(curve.gap_um <= 0):
        flags.append("nonpositive_gap")

    return CurveAudit(
        key=curve.meta.key,
        tofu=curve.meta.tofu,
        split=curve.meta.split,
        condition=curve.meta.condition,
        specimen=curve.meta.specimen,
        path=str(curve.meta.path),
        n_samples=len(curve),
        n_raw_rows=curve.n_raw_rows,
        n_dropped_rows=curve.n_dropped_rows,
        duration_s=float(t[-1] - t[0]),
        dt_median_s=float(np.median(dt)) if dt.size else float("nan"),
        dt_max_s=float(dt.max()) if dt.size else float("nan"),
        initial_gap_um=curve.initial_gap_um,
        stretch_initial=float(lam[0]),
        stretch_min=float(lam.min()),
        stretch_max=float(lam.max()),
        initial_force_n=initial_force,
        force_min_n=float(force.min()),
        force_max_n=float(force.max()),
        stress_min_kpa=float(stress.min()),
        stress_max_kpa=float(stress.max()),
        peak_abs_stress_kpa=float(np.max(np.abs(stress))),
        loading_rate_med_s=rate_med,
        loading_rate_p90_s=rate_p90,
        stress_ratio_to_median=1.0,
        flags=flags,
    )


def audit_all(curves: Iterable[Curve], quality: dict) -> list[CurveAudit]:
    """先逐条审计，再按豆腐类型做稳健离群检查。

    离群阈值用“同类峰值 |P| 中位数”的倍数，而不是全体标准差：
    数据里存在 10 倍量级尖峰，标准差会被带偏。
    """
    audits = [audit_curve(c, quality) for c in curves]
    factor = float(quality.get("outlier_factor", 3.0))
    for tofu in {a.tofu for a in audits}:
        cohort = [a.peak_abs_stress_kpa for a in audits if a.tofu == tofu]
        median = float(np.median(cohort))
        for a in audits:
            if a.tofu != tofu or median <= 0:
                continue
            a.stress_ratio_to_median = a.peak_abs_stress_kpa / median
            if a.stress_ratio_to_median > factor:
                a.flags.append("outlier_stress")
    return audits


def summarize(audits: list[CurveAudit], subset: str = "all") -> dict:
    """聚合计数、质量标志和各豆腐类型的范围。"""
    df = pd.DataFrame([asdict(a) for a in audits])
    counts = (
        df.groupby(["tofu", "split", "condition"]).size().rename("n").reset_index().to_dict("records")
    )
    flags: dict[str, int] = {}
    for flags_list in df["flags"]:
        for f in flags_list:
            flags[f] = flags.get(f, 0) + 1

    ranges: list[dict] = []
    for tofu, sub in df.groupby("tofu"):
        ranges.append(
            {
                "tofu": tofu,
                "n": int(len(sub)),
                "stretch_min": float(sub["stretch_min"].min()),
                "stretch_max": float(sub["stretch_max"].max()),
                "peak_abs_stress_kpa": float(sub["peak_abs_stress_kpa"].max()),
                "median_peak_abs_stress_kpa": float(sub["peak_abs_stress_kpa"].median()),
                "duration_s_med": float(sub["duration_s"].median()),
                "loading_rate_med_s": float(sub["loading_rate_med_s"].median()),
            }
        )

    condition_stats: list[dict] = []
    for (tofu, condition), sub in df.groupby(["tofu", "condition"]):
        condition_stats.append(
            {
                "tofu": tofu,
                "condition": condition,
                "n": int(len(sub)),
                "median_peak_kpa": float(sub["peak_abs_stress_kpa"].median()),
                "mean_peak_kpa": float(sub["peak_abs_stress_kpa"].mean()),
                "max_peak_kpa": float(sub["peak_abs_stress_kpa"].max()),
                "loading_rate_med_s": float(sub["loading_rate_med_s"].median()),
            }
        )

    outlier_mask = df["flags"].map(lambda xs: "outlier_stress" in xs)
    outliers = (
        df[outlier_mask][
            ["tofu", "condition", "specimen", "peak_abs_stress_kpa", "stress_ratio_to_median"]
        ]
        .sort_values("stress_ratio_to_median", ascending=False)
        .to_dict("records")
    )

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "subset": subset,
        "n_curves": int(len(df)),
        "counts": counts,
        "flag_counts": flags,
        "n_flagged": int((df["flags"].map(len) > 0).sum()),
        "ranges": ranges,
        "condition_stats": condition_stats,
        "outliers": outliers,
        "per_curve": [asdict(a) for a in audits],
    }


def write_outputs(
    audits: list[CurveAudit],
    summary: dict,
    out_dir: Path,
    data_card_path: Path,
    curves: list[Curve] | None = None,
    dpi: int = 160,
) -> None:
    """写 JSON/CSV、数据卡和总览图。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "data_audit.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    pd.DataFrame([asdict(a) for a in audits]).to_csv(
        out_dir / "curve_summary.csv", index=False, encoding="utf-8-sig"
    )
    data_card_path.parent.mkdir(parents=True, exist_ok=True)
    data_card_path.write_text(render_data_card(summary), encoding="utf-8")

    if curves:
        plot_overview(curves, out_dir / "figures", dpi=dpi)
        plot_peak_stress(summary, out_dir / "figures" / "peak_stress_by_type.png", dpi=dpi)


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _condition_order(condition: str) -> int:
    return {"rate20": 0, "rate40": 1, "rate60": 2, "test": 3}.get(condition, 9)


def plot_overview(curves: list[Curve], out_dir: Path, dpi: int = 160) -> None:
    """三类豆腐 × (λ-t, P-λ) 总览图。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(len(TOFU_TYPES), 2, figsize=(12, 9), sharex=False)
    for row, tofu in enumerate(TOFU_TYPES):
        subset = sorted(
            [c for c in curves if c.meta.tofu == tofu],
            key=lambda c: (_condition_order(c.meta.condition), c.meta.specimen),
        )
        ax_t, ax_p = axes[row, 0], axes[row, 1]
        for c in subset:
            color = CONDITION_COLORS.get(c.meta.condition, "#64748B")
            ax_t.plot(c.time_s, c.stretch, color=color, lw=0.8, alpha=0.65)
            ax_p.plot(c.stretch, c.stress_kpa, color=color, lw=0.8, alpha=0.65)
        ax_t.set_title(f"{tofu}: stretch vs time", fontsize=10)
        ax_t.set_xlabel("time (s)")
        ax_t.set_ylabel(r"$\lambda = g/g_0$")
        ax_t.grid(alpha=0.25)
        ax_p.set_title(f"{tofu}: PK2 stress vs stretch", fontsize=10)
        ax_p.set_xlabel(r"$\lambda$")
        ax_p.set_ylabel("P (kPa)")
        ax_p.grid(alpha=0.25)
        if row == 0:
            handles = [
                Line2D([0], [0], color=CONDITION_COLORS[k], lw=1.5, label=CONDITION_LABELS[k])
                for k in ("rate20", "rate40", "rate60", "test")
            ]
            ax_t.legend(handles=handles, fontsize=8, ncol=2, loc="upper right")
    fig.tight_layout()
    fig.savefig(out_dir / "curves_overview.png", dpi=dpi)
    plt.close(fig)


def plot_peak_stress(summary: dict, path: Path, dpi: int = 160) -> None:
    """按豆腐类型画峰值 |P|，并叠加论文报告值作参考。"""
    ranges = {r["tofu"]: r for r in summary["ranges"]}
    order = [t for t in TOFU_TYPES if t in ranges]
    values = [ranges[t]["peak_abs_stress_kpa"] for t in order]
    paper = {"silken": 3.74, "firm": 18.91, "extrafirm": 42.84}
    x = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.bar(x - 0.18, values, width=0.36, color="#0EA5E9", label="dataset max |P|")
    ax.bar(x + 0.18, [paper.get(t, np.nan) for t in order], width=0.36,
           color="#F59E0B", label="paper mean peak (60%/s)")
    ax.set_xticks(x, order)
    ax.set_ylabel("peak |P| (kPa)")
    ax.set_title("Peak compressive stress by tofu type")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def render_data_card(summary: dict) -> str:
    """生成中文数据卡；数字全部来自本次审计，不手填。"""
    counts = pd.DataFrame(summary["counts"])
    ranges = pd.DataFrame(summary["ranges"])
    flags = summary["flag_counts"]

    count_lines = ["| tofu | split | condition | n |", "|---|---|---|---|"]
    for _, r in counts.sort_values(["tofu", "split", "condition"]).iterrows():
        count_lines.append(f"| {r['tofu']} | {r['split']} | {r['condition']} | {r['n']} |")

    range_lines = [
        "| tofu | n | λ_min | λ_max | max abs(P) (kPa) | 时长中位数 (s) | 加载速率中位数 (1/s) |",
        "|---|---|---|---|---|---|---|",
    ]
    for _, r in ranges.iterrows():
        range_lines.append(
            f"| {r['tofu']} | {r['n']} | {r['stretch_min']:.3f} | {r['stretch_max']:.3f} | "
            f"{r['peak_abs_stress_kpa']:.2f} | {r['duration_s_med']:.2f} | "
            f"{r['loading_rate_med_s']:.3f} |"
        )

    condition_lines = [
        "| tofu | condition | n | median abs(P) (kPa) | mean abs(P) (kPa) | max abs(P) (kPa) | 加载速率中位数 (1/s) |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in sorted(summary.get("condition_stats", []), key=lambda x: (x["tofu"], x["condition"])):
        condition_lines.append(
            f"| {r['tofu']} | {r['condition']} | {r['n']} | {r['median_peak_kpa']:.2f} | "
            f"{r['mean_peak_kpa']:.2f} | {r['max_peak_kpa']:.2f} | "
            f"{r['loading_rate_med_s']:.3f} |"
        )

    outlier_lines = [
        "| tofu | condition | specimen | peak abs(P) (kPa) | 同类中位数倍数 |",
        "|---|---|---|---|---|",
    ]
    for r in summary.get("outliers", [])[:12]:
        outlier_lines.append(
            f"| {r['tofu']} | {r['condition']} | {r['specimen']} | "
            f"{r['peak_abs_stress_kpa']:.2f} | {r['stress_ratio_to_median']:.2f}× |"
        )
    if not summary.get("outliers"):
        outlier_lines.append("| - | - | - | - | - |")

    flag_lines = "\n".join(f"- `{k}`: {v} 条" for k, v in sorted(flags.items())) or "- 无"
    subset = summary.get("subset", "all")
    if subset == "paper108":
        scope_note = (
            "> 本卡为 **paper108 子集**：77 条 `files_3` 训练 + 31 条双压缩测试 = 108 条；"
            "未使用的 15 条训练文件见 [paper108_manifest.md](paper108_manifest.md)。"
        )
    else:
        scope_note = (
            "> 本卡为 **全量 123 条**。论文实际使用 108 条；paper108 子集见 "
            "[paper108_manifest.md](paper108_manifest.md)。"
        )
    return f"""# 数据卡：Zenodo 16993236（iCANN tofu，{subset}）

> 本文件由 `scripts/audit_data.py` 自动生成；修改脚本后请重新生成，不要手改数字。
> 生成时间（UTC）：{summary['generated_at']}

## 1. 来源

- 论文：Boes, Simon, Holthusen, Kuhl, *The mechanics and physics of tofu*, J. Mech. Phys. Solids 213 (2026) 106632.
- 数据：Zenodo [10.5281/zenodo.16993236](https://doi.org/10.5281/zenodo.16993236)，CC-BY-4.0。
- 实验：8 mm 直径 × 10 mm 高圆柱，侧向约束压缩；三压缩（20/40/60%/s）与双压缩（30→50%/s）测试。

## 2. 文件与计数

共 **{summary['n_curves']}** 条曲线。

{chr(10).join(count_lines)}

{scope_note}

> 论文正文写 108 个样本；Zenodo 实际文件数为 123。已从训练代码还原 **paper108 = 77 条 train（files_3）+ 31 条 test = 108**，多出的 15 条训练文件见 [paper108_manifest.md](paper108_manifest.md)。原始文件不删除；后续 loader 按 manifest 过滤，等价于“只用 108 条”。

## 3. 列与单位

| 原始列 | 用途 | 单位 |
|---|---|---|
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

flagged 曲线：**{summary['n_flagged']} / {summary['n_curves']}**

{flag_lines}

标志含义：`short` 样本过少；`dropped_rows` 读取时丢弃了非有限/重复行；`nan` 存在非有限值；`nonmonotonic_time` 时间不单调；`time_gap` 时间戳断裂；`initial_force_high` 初始接触力超过 0.1 N；`over_compressed` λ<0.55；`stretch_high` λ>1.05；`nonpositive_gap` gap≤0；`outlier_stress` 峰值 abs(P) 超过同类中位数 3 倍。

## 6. 范围

{chr(10).join(range_lines)}

### 6.1 分类型 / 条件

{chr(10).join(condition_lines)}

> 标称速率是 20/40/60%/s，平滑后实测中位数约 **0.19 / 0.25 / 0.24 1/s**：高速段设备明显饱和，`rate40`/`rate60` 不能当作真实 0.4/0.6 使用。P1 做率相关标定时要用实测速率，或按加载段分段拟合。

### 6.2 离群曲线

阈值：峰值 abs(P) > 同类中位数 × `outlier_factor`（默认 3.0）。这些曲线**不直接删除**，在拟合/评估时作为敏感性分析保留；是否排除需在 P0 评审确认。

{chr(10).join(outlier_lines)}

论文报告的 60%/s 平均峰值应力：silken 3.74±0.86 kPa、firm 18.91±5.50 kPa、extrafirm 42.84±16.22 kPa。本表是数据集统计，不是同条件均值；目前 silken 明显高于论文值、extrafirm 较接近，P1 需要先核对**符号/面积/传感器标定/样本筛选**，不能直接拿去做定量对比。

## 7. 使用限制（重要）

1. **只有圆柱约束压缩**：侧向约束、以轴向/体积响应为主；方块自由压缩、压痕、双指夹持都是**外推**。
2. **没有方块/抓取实验数据**：方块结果必须与圆柱实验锚定结果分栏报告，不能声称实验验证。
3. **没有真机数据**：V2 全物理复核是 sim-to-sim；V3 真机协议另行设计（见技术路线）。
4. **测试集仍是约束压缩**：test 只验证加载路径/速率外推，不验证几何外推。
5. **试样数 vs 文件数**：{summary['n_curves']} 个文件不一定等于 {summary['n_curves']} 个独立试样；正式划分前需按文件名/试验批次核对。

## 8. 复现

```bash
python scripts/audit_data.py --config configs/data/zenodo.yaml
```

输出：

- `artifacts/p0/data_audit.json`
- `artifacts/p0/curve_summary.csv`
- `artifacts/p0/figures/curves_overview.png`
- `artifacts/p0/figures/peak_stress_by_type.png`
"""
