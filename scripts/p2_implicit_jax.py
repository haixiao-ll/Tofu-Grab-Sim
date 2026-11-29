# -*- coding: utf-8 -*-
"""P2 隐式 iCANN-FEM 夹取：Newton + 指垫法向/摩擦约束（JAX）。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "data/extracted/model_training"))
from tofu_sim.sim.icann_fem import ICANNFem  # noqa: E402


def main():
    import jax
    import jax.numpy as jnp
    import mujoco

    p = argparse.ArgumentParser()
    p.add_argument("--tofu", default="firm", choices=["silken", "firm", "extrafirm"])
    p.add_argument("--target", type=float, default=0.014)
    p.add_argument("--lift", type=float, default=0.015)
    p.add_argument("--inc", type=int, default=5)
    p.add_argument("--newton", type=int, default=8)
    p.add_argument("--kn", type=float, default=5000.0)
    p.add_argument("--kf", type=float, default=3000.0)
    p.add_argument("--mu", type=float, default=1.0)
    p.add_argument("--dt-inc", type=float, default=0.005)
    a = p.parse_args()

    m = mujoco.MjModel.from_xml_path(str(ROOT / "assets/mujoco/p2_finray_tofu_coarse.xml"))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    fem = ICANNFem(a.tofu)
    fem.bind_model(m, d)
    elem = jnp.asarray(fem.elem)
    Dm_inv = jnp.asarray(fem.Dm_inv)
    V0 = jnp.asarray(fem.V0)
    N = len(fem.rest)
    rest = jnp.asarray(fem.rest)
    Cprev = jnp.asarray(fem.state.C_prev)
    Uv = jnp.asarray(fem.state.Uv)
    mass = 0.05 / N
    g = jnp.array([0.0, 0.0, -9.81])
    pk2v = jax.vmap(lambda Cp, U, C: fem._step_one(Cp, U, C, 0.0)[0])

    def f_int(xf):
        x = xf.reshape(N, 3)
        X = x[elem]
        Ds = jnp.stack([X[:, 1] - X[:, 0], X[:, 2] - X[:, 0], X[:, 3] - X[:, 0]], axis=2)
        F = Ds @ Dm_inv
        C = jnp.einsum("mji,mjk->mik", F, F)
        PK2 = pk2v(Cprev, Uv, C)
        P = F @ PK2
        G = jnp.transpose(Dm_inv, (0, 2, 1))
        grads = jnp.concatenate([-(G[:, 0] + G[:, 1] + G[:, 2])[:, None, :], G], axis=1)
        f = -V0[:, None, None] * jnp.einsum("mij,mkj->mki", P, grads)
        return jnp.zeros((N, 3)).at[elem.reshape(-1)].add(f.reshape(-1, 3)).reshape(-1)

    left_band = (np.asarray(fem.rest)[:, 0] < -0.012) & (np.asarray(fem.rest)[:, 2] > -0.001) & (np.asarray(fem.rest)[:, 2] < 0.021)
    right_band = (np.asarray(fem.rest)[:, 0] > 0.012) & (np.asarray(fem.rest)[:, 2] > -0.001) & (np.asarray(fem.rest)[:, 2] < 0.021)
    left_band = jnp.asarray(left_band); right_band = jnp.asarray(right_band)

    def contact(xf, close, lift):
        x = xf.reshape(N, 3)
        f = jnp.zeros((N, 3))
        z = x[:, 2]
        f = f.at[:, 2].add(-a.kn * jnp.minimum(z, 0.0))
        xl = -0.028 + close + 0.0044
        xr = 0.028 - close - 0.0044
        nl = a.kn * jnp.maximum(xl - x[:, 0], 0.0) * left_band
        nr = a.kn * jnp.maximum(x[:, 0] - xr, 0.0) * right_band
        f = f.at[:, 0].add(nl - nr)
        tz = rest[:, 2] + lift
        fz_l = jnp.clip(a.kf * (tz - z), -a.mu * nl, a.mu * nl) * left_band
        fz_r = jnp.clip(a.kf * (tz - z), -a.mu * nr, a.mu * nr) * right_band
        f = f.at[:, 2].add(jnp.where(lift > 0, fz_l + fz_r, 0.0))
        return f.reshape(-1)

    def residual(xf, close, lift):
        return f_int(xf) + contact(xf, close, lift) + jnp.tile(mass * g, N)

    Rfun = jax.jit(residual)
    Jfun = jax.jit(jax.jacfwd(residual))

    x = np.asarray(fem.rest, dtype=float).reshape(-1)
    for phase, n in [("settle", 1), ("close", a.inc), ("lift", a.inc)]:
        for i in range(1, n + 1):
            if phase == "settle":
                close, lift = 0.0, 0.0; tag = "settle"
            elif phase == "close":
                close, lift = a.target * i / a.inc, 0.0; tag = f"close{i}"
            else:
                close, lift = a.target, a.lift * i / a.inc; tag = f"lift{i}"
            for it in range(a.newton):
                R = np.asarray(Rfun(jnp.asarray(x), close, lift))
                nr = np.max(np.abs(R))
                if nr < 1e-3:
                    break
                J = np.asarray(Jfun(jnp.asarray(x), close, lift))
                try:
                    dx = np.linalg.solve(J, -R)
                except np.linalg.LinAlgError:
                    dx = np.linalg.lstsq(J, -R, rcond=None)[0]
                alpha = 1.0
                for _ in range(8):
                    xt = x + alpha * dx
                    Rt = np.asarray(Rfun(jnp.asarray(xt), close, lift))
                    if np.max(np.abs(Rt)) < nr:
                        x = xt; break
                    alpha *= 0.5
                else:
                    break
            xx = x.reshape(N, 3)
            print(tag, "it", it, "nr", nr, "z", xx[:, 2].min(), xx[:, 2].max())
            # 推进 iCANN 内部状态
            cf = np.asarray(contact(jnp.asarray(x), close, lift)).reshape(N, 3)
            fem.step_positions(xx, a.dt_inc, cf)
            Cprev = jnp.asarray(fem.state.C_prev); Uv = jnp.asarray(fem.state.Uv)


if __name__ == "__main__":
    raise SystemExit(main())
