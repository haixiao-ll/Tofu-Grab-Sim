# -*- coding: utf-8 -*-
"""SOFA + iCANN-FEM 原型：豆腐 block 自重/隐式积分。"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOFA = ROOT / ".tmp/sofa/SOFA_v26.06.00_Win64"
os.environ["SOFA_ROOT"] = str(SOFA)
os.environ["SOFAPYTHON3_ROOT"] = str(SOFA / "plugins/SofaPython3")
os.environ["PATH"] = str(SOFA / "bin") + os.pathsep + str(SOFA / "plugins/SofaPython3/bin") + os.pathsep + os.environ["PATH"]
sys.path.insert(0, str(SOFA / "plugins/SofaPython3/lib/python3/site-packages"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "data/extracted/model_training"))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import Sofa  # noqa: E402
import meshio  # noqa: E402
from tofu_sim.sim.icann_fem import ICANNFem, FemState  # noqa: E402


def build_fem(tofu="firm"):
    m = meshio.read(ROOT / "assets/mujoco/tofu_block_coarse.msh")
    pts = np.asarray(m.points, dtype=float)
    tets = np.asarray([c.data for c in m.cells if c.type == "tetra"][0], dtype=int)
    fem = ICANNFem(tofu)
    fem.elem = tets; fem.rest = pts
    X = pts[tets]
    Dm = np.stack([X[:, 1] - X[:, 0], X[:, 2] - X[:, 0], X[:, 3] - X[:, 0]], axis=2)
    fem.Dm_inv = np.linalg.inv(Dm)
    fem.V0 = np.abs(np.linalg.det(Dm)) / 6.0
    fem.free = np.ones(len(pts), dtype=bool)
    fem.bodyid = np.arange(len(pts)); fem.dofadr = np.arange(3 * len(pts)).reshape(len(pts), 3)
    fem.state = FemState(np.repeat(np.eye(3)[None], len(tets), axis=0),
                         np.repeat(np.eye(3)[None], len(tets), axis=0))
    return fem, pts, tets


class ICANNFF(Sofa.Core.ForceFieldVec3d):
    def __init__(self, fem, *args, **kwargs):
        Sofa.Core.ForceFieldVec3d.__init__(self, *args, **kwargs)
        self.fem = fem
        self.N = len(fem.rest)
        self.elem = jnp.asarray(fem.elem); self.Dm_inv = jnp.asarray(fem.Dm_inv); self.V0 = jnp.asarray(fem.V0)
        self.Cprev = jnp.asarray(fem.state.C_prev); self.Uv = jnp.asarray(fem.state.Uv)
        self.pk2v = jax.vmap(lambda Cp, U, C: fem._step_one(Cp, U, C, 0.0)[0])

    def force(self, xf):
        x = xf.reshape(self.N, 3); Xe = x[self.elem]
        Ds = jnp.stack([Xe[:, 1] - Xe[:, 0], Xe[:, 2] - Xe[:, 0], Xe[:, 3] - Xe[:, 0]], axis=2)
        F = Ds @ self.Dm_inv
        C = jnp.einsum("mji,mjk->mik", F, F)
        PK2 = self.pk2v(self.Cprev, self.Uv, C); P = F @ PK2
        G = jnp.transpose(self.Dm_inv, (0, 2, 1))
        grads = jnp.concatenate([-(G[:, 0] + G[:, 1] + G[:, 2])[:, None, :], G], axis=1)
        f = -self.V0[:, None, None] * jnp.einsum("mij,mkj->mki", P, grads)
        return jnp.zeros((self.N, 3)).at[self.elem.reshape(-1)].add(f.reshape(-1, 3))

    def addForce(self, m, out_force, pos, vel):
        # native test: zero force
        with out_force.writeableArray() as wa:
            wa[:] += 0.0

    def addDForce(self, params, df, dx):
        pass


def main():
    print("before build", flush=True)
    import meshio
    mm = meshio.read(ROOT / "assets/mujoco/tofu_block_coarse.msh")
    pts = np.asarray(mm.points, dtype=float)
    tets = None; fem = None
    print("after build", flush=True)
    root = Sofa.Core.Node("root")
    root.gravity = [0.0, 0.0, -9.81]
    root.dt = 0.005
    root.addObject("RequiredPlugin", pluginName=[
        "Sofa.Component.ODESolver.Backward",
        "Sofa.Component.LinearSolver.Iterative",
        "Sofa.Component.StateContainer",
        "Sofa.Component.Mass",
    ])
    root.addObject("DefaultAnimationLoop")
    root.addObject("EulerImplicitSolver")
    root.addObject("CGLinearSolver", iterations=50, tolerance=1e-6, threshold=1e-6)
    node = root.addChild("Tofu")
    node.addObject("MechanicalObject", position=pts.tolist())
    node.addObject("UniformMass", totalMass=0.05)
    ff = None
    print("before init", flush=True)
    Sofa.Simulation.initRoot(root)
    print("init ok", len(pts), "nodes", flush=True)
    for i in range(20):
        Sofa.Simulation.animate(root, root.dt)
        p = np.asarray(node.getObject("MechanicalObject").position.value)
        print(i, p[:, 2].min(), p[:, 2].max())
    print("end")


if __name__ == "__main__":
    main()
