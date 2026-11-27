# -*- coding: utf-8 -*-
"""P0 数据解析/审计的最小回归测试。

数据目录不存在时跳过（CI 无原始数据也能跑代码质量检查）。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tofu_sim.data.audit import audit_all, summarize
from tofu_sim.data.zenodo import discover_curves, load_curve, load_paper108_manifest

ROOT = Path(__file__).resolve().parents[1]
EXP_ROOT = ROOT / "data" / "extracted" / "experimental_data"
QUALITY = {
    "min_samples": 100,
    "max_initial_force_n": 0.10,
    "min_stretch": 0.55,
    "max_stretch": 1.05,
    "max_time_gap_s": 0.1,
}

pytestmark = pytest.mark.skipif(not EXP_ROOT.exists(), reason="Zenodo 数据未解压")


def test_discover_counts() -> None:
    files = discover_curves(EXP_ROOT)
    assert len(files) == 123
    assert all(p.suffix == ".txt" for p in files)


def test_load_curve_units() -> None:
    path = discover_curves(EXP_ROOT)[0]
    curve = load_curve(path, EXP_ROOT)
    assert len(curve) > 100
    assert curve.area_mm2 == pytest.approx(np.pi * 4.0**2, rel=1e-12)
    assert curve.stretch[0] == pytest.approx(1.0, abs=0.01)
    assert np.all(np.isfinite(curve.stress_kpa))
    assert curve.stress_kpa.min() < 0  # 压缩为负


def test_audit_summary() -> None:
    curves = [load_curve(p, EXP_ROOT) for p in discover_curves(EXP_ROOT)]
    audits = audit_all(curves, QUALITY)
    summary = summarize(audits)
    assert summary["n_curves"] == 123
    assert {r["tofu"] for r in summary["ranges"]} == {"silken", "firm", "extrafirm"}
    assert all(r["n"] > 0 for r in summary["ranges"])


MANIFEST = ROOT / "docs" / "03_data" / "paper108_manifest.csv"


@pytest.mark.skipif(not MANIFEST.exists(), reason="paper108 清单不存在")
def test_paper108_manifest() -> None:
    keep = load_paper108_manifest(MANIFEST)
    assert len(keep) == 108
    files = discover_curves(EXP_ROOT, MANIFEST)
    assert len(files) == 108
    for tofu in ("silken", "firm", "extrafirm"):
        n = sum(1 for p in files if f"tofu_{tofu}" in p.parts)
        assert n == 36
