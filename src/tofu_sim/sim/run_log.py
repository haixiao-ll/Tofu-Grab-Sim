# -*- coding: utf-8 -*-
"""运行日志：JSONL 事件流 + 元信息，便于定位 NaN/不收敛。"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np


def _safe(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_safe(v) for v in obj]
    return obj


class RunLogger:
    def __init__(self, root: str | Path, name: str = "run"):
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.dir = Path(root) / f"{name}_{stamp}"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / "events.jsonl"
        self._f = self.path.open("a", encoding="utf-8")
        self.event("start", python=sys.version, platform=platform.platform())

    def event(self, kind: str, **fields: Any) -> None:
        rec = {"t": datetime.now().isoformat(timespec="milliseconds"), "event": kind}
        rec.update(_safe(fields))
        self._f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self._f.flush()

    def close(self) -> None:
        self.event("end")
        self._f.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
