# -*- coding: utf-8 -*-
"""P1-B：用 paper108 的轴向曲线拟合 1D 等效粘弹模型。

模型：
    s_eq(eps) = a1 eps + a2 eps^2 + a3 eps^3        # eps = 1 - lambda
    q_i' = (g_i s_eq - q_i) / tau_i                  # 广义 Maxwell 支
    s = s_eq + sum(q_i)                              # s = -S（压缩为正）

拟合目标：paper108 的实测 S(t)（D2=B 内部为负，这里转成正的 s 拟合）。
默认：Huber/soft_l1 稳健损失；峰值 >5× 同类中位数的曲线不参与主拟合，但保留做敏感性。
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tofu_sim.data.zenodo import Curve, discover_curves, load_curve  # noqa: E402

TOFU = ("silken", "firm", "extrafirm")


@dataclass
class Series:
    name: str
    eps: np.ndarray
    s_meas: np.ndarray
    dt: np.ndarray
    peak: float
    weight: float = 1.0
    mask: np.ndarray | None = None


def _make_series(curve: Curve, sigma: float) -> Series:
    # 论文用 Gaussian 平滑 gap/force：silken 8、firm/extrafirm 3 个样本宽
    eps = 1.0 - curve.stretch
    s = -curve.stress_kpa
    if sigma > 0:
        eps = gaussian_filter1d(eps, sigma=sigma, mode="nearest")
        s = gaussian_filter1d(s, sigma=sigma, mode="nearest")
    dt = np.diff(curve.time_s, prepend=curve.time_s[0])
    # 只拟合加载段（d eps/dt > 0.02 1/s 且 s>0.02 kPa）；
    # 卸载/保持段受损伤/摩擦影响大，留给 MuJoCo 阻尼近似，不参与主拟合。
    deps = np.gradient(eps, curve.time_s)
    mask = (deps > 0.02) & (s > 0.02)
    return Series(
        name=curve.meta.key,
        eps=eps,
        s_meas=s,
        dt=dt,
        peak=float(np.max(np.abs(s))),
        mask=mask,
    )


def s_eq(eps: np.ndarray, a: np.ndarray) -> np.ndarray:
    return a[0] * eps + a[1] * eps**2 + a[2] * eps**3


def simulate(s: Series, params: np.ndarray) -> np.ndarray:
    """给定 eps(t)，返回模型 s(t)。参数顺序：a1,a2,a3,g1,tau1,g2,tau2。"""
    a = params[:3]
    g = params[3::2]
    tau = params[4::2]
    seq = s_eq(s.eps, a)
    q = np.zeros_like(g)
    out = np.empty_like(seq)
    out[0] = seq[0]
    for i in range(1, len(seq)):
        dt = max(float(s.dt[i]), 1e-6)
        decay = np.exp(-dt / tau)
        q = q * decay + g * seq[i - 1] * (1.0 - decay)
        out[i] = seq[i] + float(q.sum())
    return out


def residuals(params: np.ndarray, series: list[Series]) -> np.ndarray:
    res = []
    for s in series:
        pred = simulate(s, params)
        r = pred - s.s_meas
        mask = s.mask if s.mask is not None else np.ones_like(r, dtype=bool)
        res.append(r[mask] * s.weight)
    return np.concatenate(res)


def metrics(params: np.ndarray, series: list[Series]) -> dict:
    ss_res = 0.0
    ss_tot = 0.0
    peak_err = []
    rmse = []
    for s in series:
        pred = simulate(s, params)
        r = pred - s.s_meas
        mask = s.mask if s.mask is not None else np.ones_like(r, dtype=bool)
        r = r[mask]
        ss_res += float(np.sum(r**2))
        ss_tot += float(np.sum((s.s_meas[mask] - np.mean(s.s_meas[mask])) ** 2))
        rmse.append(float(np.sqrt(np.mean(r**2))))
        peak_err.append(float(abs(np.max(np.abs(pred[mask])) - np.max(s.s_meas[mask]))))
    return {
        "r2": 1.0 - ss_res / max(ss_tot, 1e-12),
        "rmse_kpa": float(np.mean(rmse)),
        "peak_abs_err_kpa": float(np.mean(peak_err)),
        "n_series": len(series),
    }


def fit_tofu(name: str, series: list[Series], max_nfev: int = 200) -> tuple[np.ndarray, dict]:
    # 初值：用最快曲线的峰值估 a1，再给 Maxwell 支一个中等时间常数
    peak = max(s.peak for s in series)
    a1 = max(peak / 0.30, 1.0)
    x0 = np.array([a1, a1, a1, 0.35, 0.10, 0.25, 1.0, 0.15, 5.0], dtype=float)
    lower = np.array([0.0, -5.0 * a1, -10.0 * a1, 0.0, 0.005, 0.0, 0.05, 0.0, 0.1])
    upper = np.array([20.0 * a1, 20.0 * a1, 50.0 * a1, 20.0, 20.0, 20.0, 50.0, 20.0, 100.0])
    x0 = np.clip(x0, lower + 1e-9, upper - 1e-9)

    sol = least_squares(
        residuals,
        x0,
        args=(series,),
        bounds=(lower, upper),
        loss="soft_l1",
        f_scale=0.5,
        max_nfev=max_nfev,
        verbose=0,
    )
    return sol.x, metrics(sol.x, series)


def select_median_per_condition(series: list[Series]) -> list[Series]:
    """每个 condition 选峰值最接近中位数的一条，作为材料卡代表曲线。"""
    groups: dict[str, list[Series]] = {}
    for s in series:
        key = "test" if "test" in s.name else next(
            (k for k in ("20pc", "40pc", "60pc") if k in s.name), "other"
        )
        groups.setdefault(key, []).append(s)
    picks = []
    for key, items in groups.items():
        med = float(np.median([x.peak for x in items]))
        picks.append(min(items, key=lambda x: abs(x.peak - med)))
    return picks


def representative(series: list[Series], n: int = 3) -> list[Series]:
    # 按名称里的 rate 选 20/40/60 各一条；没有就取前 n 条
    picks = []
    for key in ("20pc", "40pc", "60pc"):
        for s in series:
            if key in s.name:
                picks.append(s)
                break
    return picks[:n] or series[:n]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", default="docs/03_data/paper108_manifest.csv")
    p.add_argument("--data-root", default="data/extracted")
    p.add_argument("--out-yaml", default="configs/material/tofu_1d_params.yaml")
    p.add_argument("--out-json", default="artifacts/p1/fit_metrics.json")
    p.add_argument("--fig-dir", default="artifacts/p1/figures")
    p.add_argument("--max-nfev", type=int, default=200)
    args = p.parse_args()

    exp_root = ROOT / args.data_root / "experimental_data"
    files = discover_curves(exp_root, ROOT / args.manifest)
    curves = [load_curve(f, exp_root) for f in files]
    sigma = {"silken": 8.0, "firm": 3.0, "extrafirm": 3.0}
    by_tofu: dict[str, list[Series]] = {t: [] for t in TOFU}
    for c in curves:
        by_tofu[c.meta.tofu].append(_make_series(c, sigma[c.meta.tofu]))

    out: dict = {"model": "1d_maxwell_eq_poly3", "source": "paper108", "tofu": {}}
    all_metrics = {}
    for tofu in TOFU:
        s_all = by_tofu[tofu]
        med = float(np.median([s.peak for s in s_all]))
        # D1 默认：>5× 中位数的曲线不参与主拟合，保留在 all 里做敏感性
        main = [s for s in s_all if s.peak <= 5.0 * med]
        # 材料卡用“每个 condition 的中位试样”拟合；其余试样保留做离散度/域随机化
        fit_series = select_median_per_condition(main)
        for s in fit_series:
            s.weight = 1.0 / max(s.peak, 0.2)
        params, m = fit_tofu(tofu, fit_series, args.max_nfev)
        out["tofu"][tofu] = {
            "eq_poly": {"a1": float(params[0]), "a2": float(params[1]), "a3": float(params[2])},
            "prony": [
                {"g": float(params[3 + 2 * i]), "tau_s": float(params[4 + 2 * i])}
                for i in range(3)
            ],
            "metrics": m,
            "n_fit": len(fit_series),
            "n_total": len(s_all),
            "fit_series": [s.name for s in fit_series],
        }
        all_metrics[tofu] = m
        print(f"[fit] {tofu}: R2={m['r2']:.3f} RMSE={m['rmse_kpa']:.3f} kPa "
              f"peak_err={m['peak_abs_err_kpa']:.3f} kPa n={len(main)}/{len(s_all)}")

        # 画代表曲线
        args.fig_dir_path = ROOT / args.fig_dir
        args.fig_dir_path.mkdir(parents=True, exist_ok=True)
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
        for ax, s in zip(axes, representative(fit_series)):
            pred = simulate(s, params)
            ax.plot(s.eps, s.s_meas, color="#94A3B8", lw=1.0, label="measured")
            ax.plot(s.eps, pred, color="#DC2626", lw=1.2, label="model")
            ax.set_title(s.name.replace("conf-compr_", ""), fontsize=8)
            ax.set_xlabel("1 - lambda")
            ax.set_ylabel("s = -S (kPa)")
            ax.grid(alpha=0.25)
        axes[0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(ROOT / args.fig_dir / f"fit_{tofu}.png", dpi=150)
        plt.close(fig)

    out_path = ROOT / args.out_yaml
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(yaml.safe_dump(out, sort_keys=False, allow_unicode=True), encoding="utf-8")
    json_path = ROOT / args.out_json
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[fit] wrote {out_path}")
    print(f"[fit] wrote {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
