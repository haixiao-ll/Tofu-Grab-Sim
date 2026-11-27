# -*- coding: utf-8 -*-
"""项目路径约定。

原则：
- 所有路径从项目根目录推导，禁止在代码里写死绝对路径；
- 数据/产物目录可被环境变量覆盖，便于在服务器/容器里迁移。
"""

from __future__ import annotations

import os
from pathlib import Path


def project_root() -> Path:
    """返回项目根目录（包含 pyproject.toml 的目录）。"""
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").exists():
            return parent
    # 兜底：src/tofu_sim/core/paths.py -> 项目根
    return here.parents[3]


ROOT = Path(os.environ.get("TOFU_SIM_ROOT", project_root())).resolve()
DATA_DIR = Path(os.environ.get("TOFU_SIM_DATA", ROOT / "data")).resolve()
ARTIFACTS_DIR = Path(os.environ.get("TOFU_SIM_ARTIFACTS", ROOT / "artifacts")).resolve()
DOCS_DIR = ROOT / "docs"
CONFIGS_DIR = ROOT / "configs"


def ensure_dir(path: Path) -> Path:
    """创建目录并返回，避免调用方重复写 mkdir(parents=True)。"""
    path.mkdir(parents=True, exist_ok=True)
    return path
