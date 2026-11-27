# -*- coding: utf-8 -*-
"""P0 权重反序列化测试：不依赖 JAX。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tofu_sim.material.weights import flatten_weights, load_jax_pickle

ROOT = Path(__file__).resolve().parents[1]
PKL = (
    ROOT
    / "data"
    / "extracted"
    / "model_training"
    / "results"
    / "individual_model"
    / "tofu_silken"
    / "weights"
    / "silken_2.pkl"
)

pytestmark = pytest.mark.skipif(not PKL.exists(), reason="Zenodo 权重未解压")


def test_unpickle_silken_scalars() -> None:
    arrays = flatten_weights(load_jax_pickle(PKL))
    assert "CANN.CANN_Psi.param_vol_1" in arrays
    assert float(arrays["CANN.CANN_Psi.param_vol_1"]) == pytest.approx(5.5072947, rel=1e-6)
    omega = arrays["iCANN.iCANNve_omega.param_sum"]
    assert omega.size == 8
    assert float(omega.reshape(-1)[6]) == pytest.approx(1.6531148, rel=1e-6)


def test_unpickle_returns_numpy() -> None:
    arrays = flatten_weights(load_jax_pickle(PKL))
    assert arrays
    assert all(isinstance(v, np.ndarray) for v in arrays.values())


def test_icann_forward_smoke() -> None:
    from tofu_sim.material.icann import ICANNModel, ICANNState

    model = ICANNModel(PKL, 0.92)
    S, state = model.step(
        np.diag([0.95, 1.0, 1.0]), dt=0.01, state=ICANNState()
    )
    assert S.shape == (6,)
    assert np.all(np.isfinite(S))
    assert np.all(np.isfinite(state.Uv))
