# -*- coding: utf-8 -*-
"""P2 粘着摩擦接触：iCANN-FEM + 指垫法向/切向约束（KKT/Newton）。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "data/extracted/model_training"))
from tofu_sim.sim.icann_fem import ICANNFem, FemState  # noqa: E402


def main():
    import jax
    import jax.numpy as jnp
    import meshio

    p = argparse.ArgumentParser()
    p.add_argument("--tofu", default="firm", choices=["silken", "firm", "extrafirm"])
    p.add_argument("--target", type=float, default=0.014)
    p.add_argument("--lift", type=float, default=0.015)
    p.add_argument("--inc", type=int, default=4)
    p.add_argument("--newton", type=int, default=5)
    p.add_argument("--kn", type=float, default=2000.0)
    p.add_argument("--dt", type=float, default=0.005)
    a = p.parse_args()

    m = meshio.read(ROOT / "assets/mujoco/tofu_block_coarse.msh")
    pts = np.asarray(m.points, dtype=float)
    tets = np.asarray([c.data for c in m.cells if c.type == "tetra"][0], dtype=int)
    fem = ICANNFem(a.tofu)
    fem.elem = tets; fem.rest = pts
    X = pts[tets]
    Dm = np.stack([X[:, 1] - X[:, 0], X[:, 2] - X[:, 0], X[:, 3] - X[:, 0]], axis=2)
    fem.Dm_inv = np.linalg.inv(Dm)
    fem.V0 = np.abs(np.linalg.det(Dm)) / 6.0
    fem.free = np.ones(len(pts), dtype=bool)
    fem.bodyid = np.arange(len(pts))
    fem.dofadr = np.arange(3 * len(pts)).reshape(len(pts), 3)
    fem.state = FemState(np.repeat(np.eye(3)[None], len(tets), axis=0),
                         np.repeat(np.eye(3)[None], len(tets), axis=0))
    N = len(pts)
    elem = jnp.asarray(tets); Dm_inv = jnp.asarray(fem.Dm_inv); V0 = jnp.asarray(fem.V0)
    Cprev = jnp.asarray(fem.state.C_prev); Uv = jnp.asarray(fem.state.Uv)
    mass = 0.05 / N
    g = jnp.array([0.0, 0.0, -9.81])
    pk2v = jax.vmap(lambda Cp, U, C: fem._step_one(Cp, U, C, 0.0)[0])

    def f_int(xf):
        x = xf.reshape(N, 3); Xe = x[elem]
        Ds = jnp.stack([Xe[:, 1] - Xe[:, 0], Xe[:, 2] - Xe[:, 0], Xe[:, 3] - Xe[:, 0]], axis=2)
        F = Ds @ Dm_inv
        C = jnp.einsum("mji,mjk->mik", F, F)
        PK2 = pk2v(Cprev, Uv, C); P = F @ PK2
        G = jnp.transpose(Dm_inv, (0, 2, 1))
        grads = jnp.concatenate([-(G[:, 0] + G[:, 1] + G[:, 2])[:, None, :], G], axis=1)
        f = -V0[:, None, None] * jnp.einsum("mij,mkj->mki", P, grads)
        return jnp.zeros((N, 3)).at[elem.reshape(-1)].add(f.reshape(-1, 3)).reshape(-1)

    left_i = np.where((pts[:, 0] < -0.012) & (pts[:, 2] > -0.001) & (pts[:, 2] < 0.021))[0]
    right_i = np.where((pts[:, 0] > 0.012) & (pts[:, 2] > -0.001) & (pts[:, 2] < 0.021))[0]
    rows = []
    for i in left_i:
        r = np.zeros(3 * N); r[3 * i] = 1; rows.append(r)
        r = np.zeros(3 * N); r[3 * i + 2] = 1; rows.append(r)
    for i in right_i:
        r = np.zeros(3 * N); r[3 * i] = 1; rows.append(r)
        r = np.zeros(3 * N); r[3 * i + 2] = 1; rows.append(r)
    C = np.asarray(rows); Cj = jnp.asarray(C)
    print("constraints", C.shape, "side", len(left_i), len(right_i))

    def rhs_for(close, lift):
        xl = -0.028 + close + 0.0044
        xr = 0.028 - close - 0.0044
        out = []
        for i in left_i:
            out += [xl, pts[i, 2] + lift]
        for i in right_i:
            out += [xr, pts[i, 2] + lift]
        return np.asarray(out)

    def residual(xf, lam, rhs):
        x = xf.reshape(N, 3)
        f = f_int(xf) + jnp.tile(mass * g, N)
        f = f.at[2::3].add(-a.kn * jnp.minimum(x[:, 2], 0.0))
        return f + Cj.T @ lam, Cj @ xf - rhs

    Rfun = jax.jit(lambda xf, lam, rhs: residual(xf, lam, rhs)[0])
    Jfun = jax.jit(jax.jacfwd(lambda xf, lam, rhs: residual(xf, lam, rhs)[0], 0))

    x = pts.reshape(-1).copy()
    for phase, n in [("settle", 1), ("close", a.inc), ("lift", a.inc)]:
        for i in range(1, n + 1):
            if phase == "settle":
                close, lift = 0.0, 0.0
            elif phase == "close":
                close, lift = a.target * i / a.inc, 0.0
            else:
                close, lift = a.target, a.lift * i / a.inc
            rhs = jnp.asarray(rhs_for(close, lift))
            lam = np.zeros(C.shape[0])
            for it in range(a.newton):
                R, G = residual(jnp.asarray(x), jnp.asarray(lam), rhs)
                R = np.asarray(R); G = np.asarray(G)
                J = np.asarray(Jfun(jnp.asarray(x), jnp.asarray(lam), rhs))
                K = np.block([[J, C.T], [C, np.zeros((C.shape[0], C.shape[0]))]])
                b = -np.concatenate([R, G])
                try:
                    d = np.linalg.solve(K, b)
                except np.linalg.LinAlgError:
                    d = np.linalg.lstsq(K, b, rcond=None)[0]
                dx, dl = d[:3 * N], d[3 * N:]
                alpha = 1.0
                for _ in range(8):
                    xt = x + alpha * dx; lt = lam + alpha * dl
                    Rt, Gt = residual(jnp.asarray(xt), jnp.asarray(lt), rhs)
                    if np.max(np.abs(np.asarray(Rt))) + np.max(np.abs(np.asarray(Gt))) < np.max(np.abs(R)) + np.max(np.abs(G)):
                        x, lam = xt, lt; break
                    alpha *= 0.5
                else:
                    break
            xx = x.reshape(N, 3)
            print(phase, i, "it", it, "z", xx[:, 2].min(), xx[:, 2].max(), "lam", np.max(np.abs(lam)))
            fem.step_positions(xx, a.dt, np.zeros((N, 3)))
            Cprev = jnp.asarray(fem.state.C_prev); Uv = jnp.asarray(fem.state.Uv)


if __name__ == "__main__":
    raise SystemExit(main())
