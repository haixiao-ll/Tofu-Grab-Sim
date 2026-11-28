# -*- coding: utf-8 -*-
"""冻结 paper108 的 JAX iCANN 参考数据。

- 105 条有 `model_training/loadings` 的曲线：直接用论文预处理数据；
- 3 条缺失（firm test 10/11、extrafirm test 10）：从实验原始曲线按 149 步重采样，
  标记 `approx=True`，并在报告里单列。

输出：artifacts/p1/icann_jax/<tofu>/<rel>.npz
      artifacts/p1/icann_jax_summary.json
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL_ROOT = (ROOT / "data/extracted/model_training").resolve()
PK2_NORM = {"silken": 5.9191, "firm": 67.9279, "extrafirm": 67.9279}
RUN = {"silken": "silken_2", "firm": "firm_3", "extrafirm": "extrafirm_2"}
TOFU = ("silken", "firm", "extrafirm")
WATER = {"silken": 0.92, "firm": 0.87, "extrafirm": 0.86}


def _load_original():
    sys.path.insert(0, str(MODEL_ROOT))
    os.chdir(MODEL_ROOT)
    import jax
    import jax.numpy as jnp
    from jax import lax
    from build_network import iCANNve_feature_explicit_solid
    from helpers import data_per_t

    return jax, jnp, lax, iCANNve_feature_explicit_solid, data_per_t


def _make_jax_runner(model, jnp, lax, data_per_t, jax):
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

    return jax.jit(run)


def _approx_loadings(exp_root: Path, rel: str, norm: float, feature: float) -> tuple[np.ndarray, bool]:
    """对缺失 loadings 的 3 条 test 曲线做 149 步近似重采样。"""
    sys.path.insert(0, str(ROOT / "src"))
    from tofu_sim.data.zenodo import load_curve

    c = load_curve(exp_root / rel, exp_root)
    dt = float((c.time_s[-1] - c.time_s[0]) / 149.0)
    t_grid = np.arange(149) * dt
    gap = np.interp(t_grid, c.time_s, c.gap_um)
    force = np.interp(t_grid, c.time_s, c.force_n)
    g0 = float(np.median(c.gap_um[:10]))
    lam = gap / g0
    s_phys = -force / (c.area_mm2 * lam) * 1000.0  # D2=B
    rows = np.zeros((149, 14))
    rows[:, 0] = dt
    rows[:, 1] = lam
    rows[:, 2] = 1.0
    rows[:, 3] = 1.0
    rows[:, 7] = s_phys / norm
    rows[:, 13] = feature
    return rows, True


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", default="docs/03_data/paper108_manifest.csv")
    p.add_argument("--out-dir", default="artifacts/p1/icann_jax")
    p.add_argument("--summary", default="artifacts/p1/icann_jax_summary.json")
    p.add_argument("--md", default="docs/03_data/icann_jax_reference.md")
    args = p.parse_args()

    jax, jnp, lax, model_cls, data_per_t = _load_original()
    exp_root = ROOT / "data/extracted/experimental_data"
    load_root = MODEL_ROOT / "loadings"
    out_root = ROOT / args.out_dir
    rows = []

    paper = []
    with (ROOT / args.manifest).open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if str(r["paper108"]).strip() in {"1", "true", "True"}:
                paper.append(r["path"])

    for tofu in TOFU:
        pkl = MODEL_ROOT / f"results/individual_model/tofu_{tofu}/weights/{RUN[tofu]}.pkl"
        with pkl.open("rb") as f:
            params = pickle.load(f)
        model = model_cls([jax.random.PRNGKey(i) for i in range(4)])
        model.set_params(params)
        run_jit = _make_jax_runner(model, jnp, lax, data_per_t, jax)
        norm = PK2_NORM[tofu]

        for rel in paper:
            if not rel.startswith(f"tofu_{tofu}/"):
                continue
            load_path = load_root / rel
            approximate = False
            if load_path.exists():
                load = np.loadtxt(load_path)[:149]
            else:
                load, approximate = _approx_loadings(exp_root, rel, norm, WATER[tofu])
            out = np.asarray(run_jit(jnp.array(load))) * norm
            exp = load[:, 7:13] * norm
            err = out[1:] - exp[1:]
            ss_tot = float(np.sum((exp[1:] - exp[1:].mean()) ** 2))
            r2 = 1.0 - float(np.sum(err**2)) / max(ss_tot, 1e-12)
            save_path = out_root / rel.replace(".txt", ".npz")
            save_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                save_path,
                C=load[:, 1:7],
                exp=exp,
                model=out,
                dt=load[:, 0],
                feature=load[:, 13],
                approximate=approximate,
            )
            rows.append(
                {
                    "tofu": tofu,
                    "file": rel,
                    "approximate": approximate,
                    "r2": r2,
                    "rmse": float(np.sqrt(np.mean(err**2))),
                    "rmse_axial": float(np.sqrt(np.mean(err[:, 0] ** 2))),
                    "peak_axial_err": float(
                        abs(np.max(np.abs(out[:, 0])) - np.max(np.abs(exp[:, 0])))
                    ),
                }
            )

    out_root.mkdir(parents=True, exist_ok=True)
    (ROOT / args.summary).write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = []
    for tofu in TOFU:
        sub = [r for r in rows if r["tofu"] == tofu]
        summary.append(
            {
                "tofu": tofu,
                "n": len(sub),
                "n_approx": sum(r["approximate"] for r in sub),
                "r2_median": float(np.median([r["r2"] for r in sub])),
                "r2_gt_0.8": int(sum(r["r2"] > 0.8 for r in sub)),
                "rmse_median": float(np.median([r["rmse"] for r in sub])),
            }
        )
        print(tofu, summary[-1])

    md = ["# paper108 · JAX iCANN 参考数据", "", f"共 {len(rows)} 条。", ""]
    md += ["| tofu | n | approx | median R² | R²>0.8 | median RMSE (kPa) |", "|---|---:|---:|---:|---:|---:|"]
    for s in summary:
        md.append(
            f"| {s['tofu']} | {s['n']} | {s['n_approx']} | {s['r2_median']:.4f} | "
            f"{s['r2_gt_0.8']}/{s['n']} | {s['rmse_median']:.4f} |"
        )
    md += ["", "参考数据路径：`artifacts/p1/icann_jax/<tofu>/<file>.npz`。"]
    (ROOT / args.md).write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"wrote {ROOT / args.md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
