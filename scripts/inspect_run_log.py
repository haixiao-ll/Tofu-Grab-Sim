# -*- coding: utf-8 -*-
"""检查最近一次运行日志：状态、残差、接触数、NaN 点。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def latest_log(root: Path) -> Path:
    files = sorted(root.rglob("events.jsonl"), key=lambda p: p.stat().st_mtime)
    if not files:
        raise SystemExit(f"no events.jsonl under {root}")
    return files[-1]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--latest", action="store_true")
    p.add_argument("--path", default="")
    p.add_argument("--states", type=int, default=8)
    p.add_argument("--residuals", type=int, default=8)
    a = p.parse_args()
    path = Path(a.path) if a.path else latest_log(Path("artifacts/logs"))
    print(f"log: {path}")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    cfg = next((r for r in rows if r["event"] == "config"), None)
    if cfg:
        print("config:", {k: cfg[k] for k in cfg if k not in ("t", "event")})
    states = [r for r in rows if r["event"] == "state"]
    print(f"states: {len(states)}")
    for r in states[-a.states :]:
        c = r.get("C")
        c33 = c[2] if isinstance(c, list) and len(c) > 2 else None
        print(f"  inc={r.get('inc')} C33={c33} S33={r.get('S33')} finite={r.get('finite')} it={r.get('it')}")
    residuals = [r for r in rows if r["event"] == "residual"]
    print(f"residuals: {len(residuals)}")
    valid = [r["rmax"] for r in residuals if isinstance(r.get("rmax"), (int, float))]
    if valid:
        print(f"  max rmax={max(valid):.6g} last rmax={valid[-1]:.6g}")
    for r in residuals[-a.residuals :]:
        print(f"  inc={r.get('inc')} it={r.get('it')} tag={r.get('tag')} ncon={r.get('ncon')} rmax={r.get('rmax')} cfmax={r.get('cfmax')}")
    nans = [r for r in rows if r["event"] == "nan"]
    print(f"nan events: {len(nans)}")
    for r in nans[-3:]:
        print("  ", r)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
