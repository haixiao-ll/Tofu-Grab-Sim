# -*- coding: utf-8 -*-
"""用论文原始 JAX 模型跑完 paper108，输出 R²/RMSE/峰值误差。

依赖 jax/jaxlib 0.4.31；结果用于 P1 的“参考真值”，不进入运行时依赖。
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import sys
from functools import partial
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL_ROOT = (ROOT / "data/extracted/model_training").resolve()
PK2_NORM = {"silken": 5.9191, "firm": 67.9279, "extrafirm": 67.9279}
RUN = {"silken": "silken_2", "firm": "firm_3", "extrafirm": "extrafirm_2"}
TOFU = ("silken", "firm", "extrafirm")


def _load_original():
    sys.path.insert(0, str(MODEL_ROOT))
    os.chdir(MODEL_ROOT)
    import jax
    import jax.numpy as jnp
    from jax import lax
    from build_network import iCANNve_feature_explicit_solid
    from helpers import data_per_t

    return jax, jnp, lax, iCANNve_feature_explicit_solid, data_per_t


def _metrics(pred: np.ndarray, ref: np.ndarray) -> dict:
    n = min(len(pred), len(ref))
    pred, ref = pred[:n], ref[:n]
    err = pred[1:] - ref[1:]
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((ref[1:] - ref[1:].mean()) ** 2))
    return {
        "rmse": float(np.sqrt(np.mean(err**2))),
        "r2": 1.0 - ss_res / max(ss_tot, 1e-12),
        "rmse_axial": float(np.sqrt(np.mean(err[:, 0] ** 2))),
        "peak_axial_err": float(abs(np.max(np.abs(pred[:, 0])) - np.max(np.abs(ref[:, 0])))),
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", default="docs/03_data/paper108_manifest.csv")
    p.add_argument("--out", default="artifacts/p1/icann_jax_validation.json")
    p.add_argument("--csv", default="artifacts/p1/icann_jax_validation.csv")
    p.add_argument("--md", default="docs/03_data/icann_jax_validation.md")
    args = p.parse_args()

    jax, jnp, lax, model_cls, data_per_t = _load_original()
    exp_root = ROOT / "data/extracted/experimental_data"
    pred_root = ROOT / "data/extracted/prediction_data/individual_model"

    rows = []
    for tofu in TOFU:
        pkl = MODEL_ROOT / f"results/individual_model/tofu_{tofu}/weights/{RUN[tofu]}.pkl"
        with pkl.open("rb") as f:
            params = pickle.load(f)
        model = model_cls([jax.random.PRNGKey(i) for i in range(4)])
        model.set_params(params)

        def run(data):
            states = model.get_initial_states()

            def step(carry, n):
                states, stresses = carry
                model.set_states(states)
                d = data_per_t()
                d.set_values(data[n])
                pred = model.forward(d)
                stresses = stresses.at[n].set(pred)
                return (model.get_states(), stresses), pred

            carry, _ = lax.scan(step, (states, jnp.zeros((149, 6))), jnp.arange(149))
            return carry[1]

        run_jit = jax.jit(run)
        files = sorted(exp_root.glob(f"tofu_{tofu}/**/*.txt"))
        # 只保留 paper108
        keep = set()
        with (ROOT / args.manifest).open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                if str(r["paper108"]).strip() in {"1", "true", "True"}:
                    keep.add(r["path"])
        for f in files:
            rel = f.relative_to(exp_root).as_posix()
            if rel not in keep:
                continue
            pred_path = pred_root / rel
            if not pred_path.exists():
                continue  # 8 条 test 没有 prediction_data，暂跳过
            load = np.loadtxt(MODEL_ROOT / "loadings" / rel)[:149]
            ref = np.loadtxt(pred_path)[:, 14:20][:149]
            out = np.asarray(run_jit(jnp.array(load))) * PK2_NORM[tofu]
            m = _metrics(out, ref)
            rows.append({"tofu": tofu, "file": rel, **m})

    out_dir = (ROOT / args.out).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    (ROOT / args.out).write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    with (ROOT / args.csv).open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    summary = []
    for tofu in TOFU:
        sub = [r for r in rows if r["tofu"] == tofu]
        summary.append(
            {
                "tofu": tofu,
                "n": len(sub),
                "r2_mean": float(np.mean([r["r2"] for r in sub])),
                "r2_median": float(np.median([r["r2"] for r in sub])),
                "r2_trimmed_mean": float(np.mean([r["r2"] for r in sub if r["r2"] > -1.0])),
                "n_r2_gt_0.9": int(sum(r["r2"] > 0.9 for r in sub)),
                "rmse_mean": float(np.mean([r["rmse"] for r in sub])),
                "rmse_median": float(np.median([r["rmse"] for r in sub])),
                "rmse_axial_mean": float(np.mean([r["rmse_axial"] for r in sub])),
                "peak_axial_err_mean": float(np.mean([r["peak_axial_err"] for r in sub])),
            }
        )
        print(tofu, summary[-1])

    md = ["# paper108 · JAX 原版 iCANN 验证", ""]
    md += ["| tofu | n | median R² | trimmed mean R² | R²>0.9 | median RMSE (kPa) | mean axial RMSE | mean peak err |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for s in summary:
        md.append(
            f"| {s['tofu']} | {s['n']} | {s['r2_median']:.4f} | {s['r2_trimmed_mean']:.4f} | "
            f"{s['n_r2_gt_0.9']}/{s['n']} | {s['rmse_median']:.4f} | "
            f"{s['rmse_axial_mean']:.4f} | {s['peak_axial_err_mean']:.4f} |"
        )
    md += ["", "逐条明细见 `artifacts/p1/icann_jax_validation.csv`。"]
    (ROOT / args.md).write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"wrote {ROOT / args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
