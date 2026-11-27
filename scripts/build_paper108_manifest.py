# -*- coding: utf-8 -*-
"""从论文训练代码还原 paper108 子集。

依据：`model_training/runs/run_*.py` 里显式列出的 `files_3`（最终 run 的训练文件）
+ 各自 `test/` 目录（31 条双压缩测试）。

输出：
  docs/03_data/paper108_manifest.csv   # 123 条全量，paper108=1/0
  docs/03_data/paper108_manifest.md    # 计数与 15 条未使用文件清单

注意：不删除原始文件；后续 loader 按 manifest 过滤，等价于“只用 108 条”，
同时保留 15 条用于敏感性/失败分析。
"""

from __future__ import annotations

import argparse
import ast
import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOFU = ("silken", "firm", "extrafirm")
RUN_FILE = {"silken": "run_silken.py", "firm": "run_firm.py", "extrafirm": "run_extrafirm.py"}


def _files3(run_path: Path) -> list[str]:
    tree = ast.parse(run_path.read_text(encoding="utf-8"))
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "files_3"
        ):
            return list(ast.literal_eval(node.value))
    raise ValueError(f"{run_path} 找不到 files_3")


def build(exp_root: Path) -> list[dict]:
    used: dict[str, set[str]] = {}
    for tofu in TOFU:
        run_path = exp_root.parent / "model_training" / "runs" / RUN_FILE[tofu]
        used[tofu] = set(_files3(run_path))

    rows: list[dict] = []
    for path in sorted(exp_root.rglob("*.txt")):
        rel = path.relative_to(exp_root)
        parts = rel.parts
        tofu = parts[0].removeprefix("tofu_")
        split = parts[1]
        condition = parts[2] if len(parts) > 3 else "test"
        key = rel.with_suffix("").as_posix()
        in_paper = split == "test" or key in used[tofu]
        rows.append(
            {
                "tofu": tofu,
                "split": split,
                "condition": condition,
                "specimen": path.stem,
                "path": rel.as_posix(),
                "paper108": int(in_paper),
            }
        )
    return rows


def render_md(rows: list[dict]) -> str:
    paper = [r for r in rows if r["paper108"]]
    extra = [r for r in rows if not r["paper108"]]
    counts = Counter((r["tofu"], r["split"], r["condition"]) for r in paper)

    lines = [
        "# paper108 子集清单",
        "",
        "> 由 `scripts/build_paper108_manifest.py` 从论文训练代码自动还原。",
        "> 论文的 108 = 77 条训练（`files_3`）+ 31 条测试（双压缩）；",
        "> Zenodo 共 123 条，多出的 15 条是训练代码未使用的文件。",
        "",
        f"- 全量：{len(rows)}",
        f"- paper108：{len(paper)}",
        f"- 未使用：{len(extra)}",
        "",
        "## 计数",
        "",
        "| tofu | split | condition | n |",
        "|---|---|---|---|",
    ]
    for (tofu, split, cond), n in sorted(counts.items()):
        lines.append(f"| {tofu} | {split} | {cond} | {n} |")
    lines += ["", "## 未使用的 15 条", "", "| tofu | split | condition | specimen |", "|---|---|---|---|"]
    for r in extra:
        lines.append(f"| {r['tofu']} | {r['split']} | {r['condition']} | {r['specimen']} |")
    lines += [
        "",
        "## 使用方式",
        "",
        "后续 `discover_curves(..., manifest=...)` 只保留 `paper108=1` 的行；",
        "原始文件不删除，15 条未使用文件保留作敏感性/失败分析。",
        "",
        "复现：`python scripts/build_paper108_manifest.py`",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    p = argparse.ArgumentParser(description="还原 paper108 子集")
    p.add_argument("--data-root", default="data/extracted")
    p.add_argument("--csv", default="docs/03_data/paper108_manifest.csv")
    p.add_argument("--md", default="docs/03_data/paper108_manifest.md")
    args = p.parse_args()

    exp_root = ROOT / args.data_root / "experimental_data"
    rows = build(exp_root)
    paper = sum(r["paper108"] for r in rows)
    if paper != 108:
        raise SystemExit(f"paper108 计数异常: {paper} != 108")
    for tofu in TOFU:
        n = sum(r["paper108"] for r in rows if r["tofu"] == tofu)
        if n != 36:
            raise SystemExit(f"{tofu} paper108 计数异常: {n} != 36")

    csv_path = ROOT / args.csv
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    md_path = ROOT / args.md
    md_path.write_text(render_md(rows), encoding="utf-8")
    print(f"wrote {csv_path} ({len(rows)} rows, paper108={paper})")
    print(f"wrote {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
