# -*- coding: utf-8 -*-
"""P1-B v1：按 condition 拟合率相关超弹包络。

为什么不用单一 Maxwell：
- 三类豆腐的加/卸载滞后和试样间差异很大；单套 `s_eq + Prony` 在 paper108 上
  R² 只有 0.43–0.71，Maxwell 支的 g 被压到 ~0（退化成纯弹性）。
- 对抓取最关键是**加载包络**（同样 λ 下需要多大夹持力），因此按 condition
  选“中位试样”，只拟合首次加载段：s = a1 e + a2 e² + a3 e³。

输出：configs/material/tofu_1d_envelope.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tofu_sim.data.zenodo import discover_curves, load_curve  # noqa: E402

TOFU = ("silken", "firm", "extrafirm")
SIGMA = {"silken": 8.0, "firm": 3.0, "extrafirm": 3.0}


def first_loading(eps: np.ndarray, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    peaks, _ = find_peaks(eps, distance=100, prominence=0.02)
    end = int(peaks[0]) if len(peaks) else int(np.argmax(eps))
    e, y = eps[:end], s[:end]
    mask = e > 0.02
    return e[mask], y[mask]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", default="docs/03_data/paper108_manifest.csv")
    p.add_argument("--data-root", default="data/extracted")
    p.add_argument("--out", default="configs/material/tofu_1d_envelope.yaml")
    p.add_argument("--fig-dir", default="artifacts/p1/figures")
    args = p.parse_args()

    exp_root = ROOT / args.data_root / "experimental_data"
    files = discover_curves(exp_root, ROOT / args.manifest)
    by: dict[tuple[str, str], list[tuple[np.ndarray, np.ndarray, str]]] = {}
    for f in files:
        c = load_curve(f, exp_root)
        sig = SIGMA[c.meta.tofu]
        eps = gaussian_filter1d(1.0 - c.stretch, sig, mode="nearest")
        s = gaussian_filter1d(-c.stress_kpa, sig, mode="nearest")
        cond = "test" if c.meta.split == "test" else c.meta.condition
        by.setdefault((c.meta.tofu, cond), []).append((eps, s, c.meta.key))

    out = {"model": "1d_rate_dependent_envelope_poly3", "source": "paper108", "tofu": {}}
    fig_dir = ROOT / args.fig_dir
    fig_dir.mkdir(parents=True, exist_ok=True)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for tofu in TOFU:
        out["tofu"][tofu] = {}
        conds = sorted({k[1] for k in by if k[0] == tofu})
        fig, axes = plt.subplots(1, len(conds), figsize=(4 * len(conds), 3.4), sharey=True)
        if len(conds) == 1:
            axes = [axes]
        for ax, cond in zip(axes, conds):
            items = by[(tofu, cond)]
            peaks = [float(np.max(s)) for _, s, _ in items]
            med = float(np.median(peaks))
            eps, s, key = min(items, key=lambda x: abs(float(np.max(x[1])) - med))
            e, y = first_loading(eps, s)
            coef = np.polyfit(e, y, 3)
            pred = np.polyval(coef, e)
            r2 = 1.0 - float(np.sum((pred - y) ** 2)) / float(np.sum((y - y.mean()) ** 2))
            out["tofu"][tofu][cond] = {
                "specimen": key,
                "coef_desc": [float(x) for x in coef],
                "r2": r2,
                "n_points": int(len(e)),
                "peak_kpa": float(np.max(y)),
            }
            ax.plot(e, y, color="#94A3B8", lw=1.2, label="measured")
            ax.plot(e, pred, color="#DC2626", lw=1.4, label="poly3")
            ax.set_title(f"{tofu} / {cond}  R2={r2:.3f}", fontsize=8)
            ax.set_xlabel("1 - lambda")
            ax.set_ylabel("s = -S (kPa)")
            ax.grid(alpha=0.25)
            print(f"[env] {tofu}/{cond}: R2={r2:.3f} peak={np.max(y):.2f} kPa")
        axes[0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(fig_dir / f"envelope_{tofu}.png", dpi=150)
        plt.close(fig)

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(yaml.safe_dump(out, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print(f"[env] wrote {out_path}")
    (ROOT / "artifacts/p1/envelope_metrics.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
