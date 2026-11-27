# -*- coding: utf-8 -*-
"""把 Zenodo zip 解压到 data/extracted（跳过 __pycache__）。"""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="解压 iCANN_tofu.zip")
    p.add_argument("--zip", default="data/raw/iCANN_tofu.zip")
    p.add_argument("--out", default="data/extracted")
    p.add_argument("--force", action="store_true", help="覆盖已存在文件")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    zip_path = ROOT / args.zip
    out_dir = ROOT / args.out
    if not zip_path.exists():
        print(f"找不到 {zip_path}", file=sys.stderr)
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)

    n = 0
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            name = info.filename
            if "__pycache__" in name or name.endswith(".pyc"):
                continue
            target = (out_dir / name).resolve()
            if not str(target).startswith(str(out_dir.resolve())):
                raise RuntimeError(f"zip 路径越界: {name}")
            if target.exists() and not args.force:
                continue
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, target.open("wb") as dst:
                dst.write(src.read())
            n += 1
    print(f"解压完成: {n} 个文件 -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
