# -*- coding: utf-8 -*-
"""P1 材料卡回归测试。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
ENVELOPE = ROOT / "configs" / "material" / "tofu_1d_envelope.yaml"


@pytest.mark.skipif(not ENVELOPE.exists(), reason="材料卡尚未生成")
def test_envelope_params() -> None:
    data = yaml.safe_load(ENVELOPE.read_text(encoding="utf-8"))
    assert data["model"] == "1d_rate_dependent_envelope_poly3"
    assert set(data["tofu"]) == {"silken", "firm", "extrafirm"}
    for tofu, conds in data["tofu"].items():
        assert len(conds) >= 3, tofu
        for cond, item in conds.items():
            coef = np.asarray(item["coef_desc"], dtype=float)
            assert coef.shape == (4,)
            assert np.all(np.isfinite(coef))
            assert 0.0 <= float(item["r2"]) <= 1.0
            assert float(item["peak_kpa"]) > 0
