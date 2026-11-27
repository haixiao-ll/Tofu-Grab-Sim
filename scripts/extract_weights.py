# -*- coding: utf-8 -*-
"""提取 Zenodo 中三类豆腐的 iCANN 权重并生成清单。

用法：
    python scripts/extract_weights.py --config configs/data/zenodo.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tofu_sim.core.config import load_yaml  # noqa: E402
from tofu_sim.core.paths import ROOT as PROJECT_ROOT  # noqa: E402
from tofu_sim.material.weights import (  # noqa: E402
    flatten_weights,
    load_jax_pickle,
    save_npz,
    summarize_weights,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="提取 iCANN 权重（不依赖 JAX）")
    p.add_argument("--config", default="configs/data/zenodo.yaml")
    p.add_argument("--root", default=None)
    p.add_argument("--out", default="artifacts/p0/weights")
    p.add_argument("--inventory", default="docs/03_data/weights_inventory.md")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_yaml(PROJECT_ROOT / args.config)
    data_root = Path(args.root) if args.root else PROJECT_ROOT / cfg["root"]
    files = sorted(data_root.glob("model_training/results/individual_model/*/weights/*.pkl"))
    files = [p for p in files if not p.stem.endswith("_losses")]
    if not files:
        print(f"找不到权重文件: {data_root}/model_training/...", file=sys.stderr)
        return 2

    out_dir = PROJECT_ROOT / args.out
    entries = []
    for p in files:
        rel = p.relative_to(data_root)
        tofu = p.parents[1].name.removeprefix("tofu_")
        run = p.stem
        arrays = flatten_weights(load_jax_pickle(p))
        out_path = out_dir / f"{tofu}__{run}.npz"
        save_npz(out_path, arrays)
        info = summarize_weights(arrays)
        entries.append(
            {
                "file": str(rel).replace("\\", "/"),
                "tofu": tofu,
                "run": run,
                "npz": str(out_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                **info,
            }
        )
        print(f"[weights] {tofu}/{run}: {len(arrays)} arrays -> {out_path.name}")

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "n_files": len(entries),
        "entries": entries,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "weights_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    inv = _render_inventory(summary)
    inv_path = PROJECT_ROOT / args.inventory
    inv_path.parent.mkdir(parents=True, exist_ok=True)
    inv_path.write_text(inv, encoding="utf-8")
    print(f"[weights] wrote {out_dir / 'weights_summary.json'}")
    print(f"[weights] wrote {inv_path}")
    return 0


def _render_inventory(summary: dict) -> str:
    lines = [
        "# iCANN 权重清单",
        "",
        "> 由 `scripts/extract_weights.py` 自动生成。JAX pickle 通过自定义 Unpickler",
        "> 还原为 numpy；未安装 JAX。`*_1`/`*_2` 等后缀暂按“独立训练 run”处理，",
        "> 是否为最终模型需在 P1 与论文系数/曲线核对后再定。",
        "",
        f"生成时间（UTC）：{summary['generated_at']}",
        "",
        "| tofu | run | arrays | npz |",
        "|---|---|---|---|",
    ]
    for e in summary["entries"]:
        lines.append(f"| {e['tofu']} | {e['run']} | {e['n_arrays']} | `{e['npz']}` |")
    lines += [
        "",
        "## 标量参数（节选）",
        "",
        "完整标量见 `artifacts/p0/weights/weights_summary.json`。",
        "",
        "| tofu/run | 关键标量 | 值 |",
        "|---|---|---|",
    ]
    for e in summary["entries"]:
        scalars = e.get("scalars", {})
        picks = [
            (k, v)
            for k, v in scalars.items()
            if k.endswith("param_vol_1") or k.endswith("param_vol_2") or k.endswith("param_iso_2")
        ]
        for k, v in picks[:4]:
            lines.append(f"| {e['tofu']}/{e['run']} | `{k}` | {v:.6g} |")
    lines += [
        "",
        "## 下一步（P1）",
        "",
        "1. 对照 `model_training/potential.py`、`energy.py`、`AddOn_networks.py` 还原前向；",
        "2. 用论文报告的系数/曲线核对每个 run，确定最终模型；",
        "3. 数值切线用有限差分校验，再进入 MuJoCo 标定。",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
