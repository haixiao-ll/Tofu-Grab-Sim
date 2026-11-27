# -*- coding: utf-8 -*-
"""P0 数据审计 CLI。

用法：
    python scripts/audit_data.py --config configs/data/zenodo.yaml
    python scripts/audit_data.py --limit 3 --no-plots   # 快速冒烟
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tofu_sim.core.config import load_yaml  # noqa: E402
from tofu_sim.core.paths import ROOT as PROJECT_ROOT  # noqa: E402
from tofu_sim.data.audit import audit_all, summarize, write_outputs  # noqa: E402
from tofu_sim.data.zenodo import discover_curves, load_curve  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="审计 Zenodo tofu 实验曲线")
    p.add_argument("--config", default="configs/data/zenodo.yaml")
    p.add_argument("--root", default=None, help="覆盖 config 中的 data root")
    p.add_argument("--out", default="artifacts/p0")
    p.add_argument("--data-card", default="docs/03_data/data_card.md")
    p.add_argument("--limit", type=int, default=0, help="只处理前 N 条，用于冒烟")
    p.add_argument("--no-plots", action="store_true")
    p.add_argument("--paper108", action="store_true", help="只审计 paper108 子集")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_yaml(PROJECT_ROOT / args.config)
    data_root = Path(args.root) if args.root else PROJECT_ROOT / cfg["root"]
    exp_root = data_root / cfg["experimental_subdir"]

    diameter_mm = float(cfg["specimen"]["diameter_mm"])
    gap_samples = int(cfg["quality"]["initial_gap_samples"])
    quality = cfg["quality"]

    manifest = None
    if args.paper108:
        manifest = PROJECT_ROOT / cfg["paper108_manifest"]
        if args.out == "artifacts/p0":
            args.out = "artifacts/p0_paper108"
        if args.data_card == "docs/03_data/data_card.md":
            args.data_card = "docs/03_data/data_card_paper108.md"
    files = discover_curves(exp_root, manifest)
    if args.limit:
        files = files[: args.limit]
    print(f"[audit] {len(files)} curves under {exp_root}")

    curves = [
        load_curve(f, exp_root, diameter_mm=diameter_mm, initial_gap_samples=gap_samples)
        for f in files
    ]
    audits = audit_all(curves, quality)
    summary = summarize(audits, subset="paper108" if args.paper108 else "all")

    out_dir = PROJECT_ROOT / args.out
    card_path = PROJECT_ROOT / args.data_card
    write_outputs(
        audits,
        summary,
        out_dir=out_dir,
        data_card_path=card_path,
        curves=None if args.no_plots else curves,
        dpi=int(cfg["plot"]["dpi"]),
    )

    print(f"[audit] curves={summary['n_curves']} flagged={summary['n_flagged']}")
    for r in summary["ranges"]:
        print(
            f"  {r['tofu']:<9} n={r['n']:<3} "
            f"lambda=[{r['stretch_min']:.3f},{r['stretch_max']:.3f}] "
            f"max|P|={r['peak_abs_stress_kpa']:.2f} kPa"
        )
    print(f"[audit] wrote {out_dir}")
    print(f"[audit] wrote {card_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
