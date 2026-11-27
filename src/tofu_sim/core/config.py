# -*- coding: utf-8 -*-
"""轻量配置加载：YAML -> dict，并做最基本的字段校验。

P0 不引入复杂配置框架；等 P1 场景/控制器多起来，再换 pydantic 模型。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_yaml(path: str | Path) -> dict[str, Any]:
    """读取 YAML；空文件返回空 dict。"""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"配置文件不存在: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"配置文件顶层必须是 mapping: {path}")
    return data


def require_keys(data: dict[str, Any], keys: list[str], where: str) -> None:
    """检查必需键，错误信息带上下文，方便定位。"""
    missing = [k for k in keys if k not in data]
    if missing:
        raise KeyError(f"{where} 缺少字段: {missing}")
