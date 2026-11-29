# -*- coding: utf-8 -*-
"""P2 KKT 接触（主动集版）：iCANN-FEM 豆腐 + 指垫法向/粘着切向约束。"""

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
    p.add_argument("--tofu", default="firm")
    p.add_argument("--target", type=float, default=0.014)
    p.add_argument("--lift", type=float, default=0.015)
    p.add_argument("--inc", type=int, default=5)
    p.add_argument("--newton", type=int, default=5)
    p.add_argument("--kn", type=float, default=2000.0)
    p.add_argument("--mu", type=float, default=1.0)
    p.add_argument("--dt", type=float, default=0.005)
    a = p.parse_args()

    m = meshio.read(ROOT / "assets/mujoco/tofu_block_coarse.msh")
    pts = np.asarray(m.points, dtype=float)
    tets = np.asarray([c.data for c in m.cells if c.type == "tetra"][0], dtype=int)
    N = len(pts)
    fem = ICANNFem(a.tofu)
    fem.elem = tets; fem.rest = pts
    X = pts[tets]
    Dm = np.stack([X[:, 1] - X[:, 0], X[:, 2] - X[:, 0], X[:, 3] - X[:, 0]], axis=2)
    fem.Dm_inv = np.linalg.inv(Dm)
    fem.V0 = np.abs(np.linalg.det(Dm)) / 6.0
    fem.free = np.ones(N, dtype=bool)
    fem.bodyid = np.arange(N); fem.dofadr = np.arange(3 * N).reshape(N, 3)
    fem.state = FemState(np.repeat(np.eye(3)[None], len(tets), axis=0),
                         np.repeat(np.eye(3)[None], len(tets), axis=0))
    elem = jnp.asarray(tets); Dm_inv = jnp.asarray(fem.Dm_inv); V0 = jnp.asarray(fem.V0)
    mass = 0.05 / N; g = jnp.array([0.0, 0.0, -9.81])
    left_i = np.where((pts[:, 0] < -0.012) & (pts[:, 2] > -0.001) & (pts[:, 2] < 0.021))[0]
    right_i = np.where((pts[:, 0] > 0.012) & (pts[:, 2] > -0.001) & (pts[:, 2] < 0.021))[0]
    print("side", len(left_i), len(right_i))

    def build_c(close, lift):
        xl = -0.028 + close + 0.0044
        xr = 0.028 - close - 0.0044
        rows = []; rhs = []
        for i in left_i:
            if xl > -0.0152:
                r = np.zeros(3 * N); r[3 * i] = 1; rows.append(r); rhs.append(xl)
                if lift > 0:
                    r = np.zeros(3 * N); r[3 * i + 2] = 1; rows.append(r); rhs.append(pts[i, 2] + lift)
        for i in right_i:
            if xr < 0.0152:
                r = np.zeros(3 * N); r[3 * i] = 1; rows.append(r); rhs.append(xr)
                if lift > 0:
                    r = np.zeros(3 * N); r[3 * i + 2] = 1; rows.append(r); rhs.append(pts[i, 2] + lift)
        if not rows:
            return np.zeros((0, 3 * N)), np.zeros(0)
        return np.asarray(rows), np.asarray(rhs)

    x = pts.reshape(-1).copy()
    for phase, n in [("settle", 1), ("close", a.inc), ("lift", a.inc)]:
        for k in range(1, n + 1):
            if phase == "settle":
                close, lift = 0.0, 0.0
            elif phase == "close":
                close, lift = a.target * k / a.inc, 0.0
            else:
                close, lift = a.target, a.lift * k / a.inc
            C, rhs = build_c(close, lift)
            Cj = jnp.asarray(C); rhsj = jnp.asarray(rhs)
            Cprev = jnp.asarray(fem.state.C_prev); Uv = jnp.asarray(fem.state.Uv)
            pk2v = jax.vmap(lambda Cp, U, Cc: fem._step_one(Cp, U, Cc, 0.0)[0])

            def f_int(xf):
                xx = xf.reshape(N, 3); Xe = xx[elem]
                Ds = jnp.stack([Xe[:, 1] - Xe[:, 0], Xe[:, 2] - Xe[:, 0], Xe[:, 3] - Xe[:, 0]], axis=2)
                F = Ds @ Dm_inv; Cc = jnp.einsum("mji,mjk->mik", F, F)
                PK2 = pk2v(Cprev, Uv, Cc); P = F @ PK2
                G = jnp.transpose(Dm_inv, (0, 2, 1))
                grads = jnp.concatenate([-(G[:, 0] + G[:, 1] + G[:, 2])[:, None, :], G], axis=1)
                f = -V0[:, None, None] * jnp.einsum("mij,mkj->mki", P, grads)
                return jnp.zeros((N, 3)).at[elem.reshape(-1)].add(f.reshape(-1, 3)).reshape(-1)

            def res(xf, lam):
                xx = xf.reshape(N, 3)
                f = f_int(xf) + jnp.tile(mass * g, N)
                f = f.at[2::3].add(-a.kn * jnp.minimum(xx[:, 2], 0.0))
                return f + Cj.T @ lam, Cj @ xf - rhsj

            Rf = jax.jit(lambda xf, lam: res(xf, lam)[0])
            Jf = jax.jit(jax.jacfwd(lambda xf, lam: res(xf, lam)[0], 0))
            lam = np.zeros(C.shape[0])
            for it in range(a.newton):
                R, G = res(jnp.asarray(x), jnp.asarray(lam))
                R = np.asarray(R); G = np.asarray(G)
                J = np.asarray(Jf(jnp.asarray(x), jnp.asarray(lam)))
                if C.shape[0]:
                    K = np.block([[J, C.T], [C, np.zeros((C.shape[0], C.shape[0]))]])
                    b = -np.concatenate([R, G])
                else:
                    K = J; b = -R
                try:
                    d = np.linalg.solve(K, b)
                except np.linalg.LinAlgError:
                    d = np.linalg.lstsq(K, b, rcond=None)[0]
                dx = d[:3 * N]; dl = d[3 * N:] if C.shape[0] else np.zeros(0)
                alpha = 1.0
                for _ in range(8):
                    xt = x + alpha * dx; lt = lam + alpha * dl
                    Rt, Gt = res(jnp.asarray(xt), jnp.asarray(lt))
                    gmax = np.max(np.abs(np.asarray(Gt))) if C.shape[0] else 0.0
                    g0 = np.max(np.abs(G)) if C.shape[0] else 0.0
                    if np.max(np.abs(np.asarray(Rt))) + gmax < np.max(np.abs(R)) + g0:
                        x, lam = xt, lt; break
                    alpha *= 0.5
                else:
                    break
            xx = x.reshape(N, 3)
            print(phase, k, "C", C.shape[0], "it", it, "z", xx[:, 2].min(), xx[:, 2].max(), "lam", np.max(np.abs(lam)) if len(lam) else 0)
            fem.step_positions(xx, a.dt, np.zeros((N, 3)))


if __name__ == "__main__":
    raise SystemExit(main())
