# -*- coding: utf-8 -*-
"""P2 SOFA 豆腐夹取：Tet FEM + 解析指垫接触（可渲染）。"""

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

import meshio  # noqa: E402
import Sofa  # noqa: E402


class GripFF(Sofa.Core.ForceFieldVec3d):
    def __init__(self, rest, *args, **kwargs):
        Sofa.Core.ForceFieldVec3d.__init__(self, *args, **kwargs)
        self.rest = rest.copy()
        self.close = 0.0
        self.lift = 0.0
        self.kn = 1500.0
        self.kf = 1200.0
        self.mu = 1.0

    def addForce(self, m, out_force, pos, vel):
        x = np.asarray(pos.value)
        f = np.zeros_like(x)
        # table
        f[:, 2] += -self.kn * np.minimum(x[:, 2], 0.0)
        xl = -0.028 + self.close + 0.0044
        xr = 0.028 - self.close - 0.0044
        left = self.rest[:, 0] < -0.012
        right = self.rest[:, 0] > 0.012
        nl = np.maximum(xl - x[:, 0], 0.0) * left
        nr = np.maximum(x[:, 0] - xr, 0.0) * right
        f[:, 0] += nl - nr
        fz = np.clip(self.kf * (self.lift - (x[:, 2] - self.rest[:, 2])), -self.mu * nl, self.mu * nl) * left
        fz += np.clip(self.kf * (self.lift - (x[:, 2] - self.rest[:, 2])), -self.mu * nr, self.mu * nr) * right
        f[:, 2] += fz if self.lift > 0 else 0.0
        with out_force.writeableArray() as wa:
            wa[:] += f

    def addDForce(self, params, df, dx):
        # 简化切线：法向/桌面弹簧
        d = np.asarray(dx.value)
        f = np.zeros_like(d)
        f[:, 2] += -self.kn * np.minimum(d[:, 2], 0.0)
        with df.writeableArray() as wa:
            wa[:] += f * params["kFactor"]


def main():
    nx, ny, nz = 10, 10, 6
    xs = np.linspace(-0.015, 0.015, nx)
    ys = np.linspace(-0.015, 0.015, ny)
    zs = np.linspace(0.0, 0.020, nz)
    pts = np.array([[x, y, z] for z in zs for y in ys for x in xs], dtype=float)
    root = Sofa.Core.Node("root")
    root.dt = 0.002
    root.gravity = [0.0, 0.0, -9.81]
    root.addObject("RequiredPlugin", pluginName=[
        "Sofa.Component.AnimationLoop",
        "Sofa.Component.StateContainer",
        "Sofa.Component.Mass",
        "Sofa.Component.Topology.Container.Grid",
        "Sofa.Component.SolidMechanics.FEM.Elastic",
        "Sofa.Component.ODESolver.Backward",
        "Sofa.Component.LinearSolver.Iterative",
    ])
    root.addObject("DefaultAnimationLoop")
    root.addObject("EulerImplicitSolver")
    root.addObject("CGLinearSolver", iterations=80, tolerance=1e-6, threshold=1e-8)
    n = root.addChild("Tofu")
    n.addObject("MechanicalObject", name="dofs")
    n.addObject("RegularGridTopology", name="mesh", nx=nx, ny=ny, nz=nz,
                xmin=-0.015, xmax=0.015, ymin=-0.015, ymax=0.015, zmin=0.0, zmax=0.020)
    n.addObject("UniformMass", totalMass=0.05)
    n.addObject("TetrahedronFEMForceField", name="fem", youngModulus=1200.0, poissonRatio=0.45, method="large")
    class _Dummy: close=0.0; lift=0.0
    ff = _Dummy()
    Sofa.Simulation.initRoot(root)
    print("init", flush=True)
    for i in range(100):
        ff.close = 0.0; ff.lift = 0.0
        Sofa.Simulation.animate(root, root.dt)
    print("settle", flush=True)
    for i in range(1, 11):
        ff.close = 0.014 * i / 10
        Sofa.Simulation.animate(root, root.dt)
    print("close", flush=True)
    for i in range(1, 21):
        ff.close = 0.014; ff.lift = 0.012 * i / 20
        Sofa.Simulation.animate(root, root.dt)
        p = np.asarray(n.getObject("dofs").position.value)
        print("lift", i, p[:, 2].min(), p[:, 2].max(), flush=True)
    np.save(ROOT / "artifacts/p2/sofa_tofu.npy", np.asarray(n.getObject("dofs").position.value))


if __name__ == "__main__":
    main()
