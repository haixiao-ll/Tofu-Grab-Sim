# -*- coding: utf-8 -*-
"""P2 SOFA grid FEM 豆腐抓取：ConstantForceField 解析指垫接触。"""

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

import Sofa  # noqa: E402

NX, NY, NZ = 10, 10, 6
REST = np.array([[x, y, z] for z in np.linspace(0, .02, NZ) for y in np.linspace(-.015, .015, NY) for x in np.linspace(-.015, .015, NX)], dtype=float)
N = len(REST)
LEFT = REST[:, 0] < -0.012
RIGHT = REST[:, 0] > 0.012


def contact_force(x, close, lift, kn=4000.0, kf=3000.0, mu=1.5):
    f = np.zeros_like(x)
    f[:, 2] += -kn * np.minimum(x[:, 2], 0.0)
    xl = -0.028 + close + 0.0044
    xr = 0.028 - close - 0.0044
    nl = np.maximum(xl - x[:, 0], 0.0) * LEFT
    nr = np.maximum(x[:, 0] - xr, 0.0) * RIGHT
    f[:, 0] += nl - nr
    if lift > 0:
        tz = lift
        fz = np.clip(kf * (tz - (x[:, 2] - REST[:, 2])), -mu * nl, mu * nl) * LEFT
        fz += np.clip(kf * (tz - (x[:, 2] - REST[:, 2])), -mu * nr, mu * nr) * RIGHT
        f[:, 2] += fz
    return f



class ContactFF(Sofa.Core.ForceFieldVec3d):
    def __init__(self, *args, **kwargs):
        Sofa.Core.ForceFieldVec3d.__init__(self, *args, **kwargs)
        self.close = 0.0
        self.lift = 0.0

    def addForce(self, m, out_force, pos, vel):
        f = contact_force(np.asarray(pos.value), self.close, self.lift)
        with out_force.writeableArray() as wa:
            wa[:] += f

    def addDForce(self, params, df, dx):
        pass

def main():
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
        "Sofa.Component.MechanicalLoad",
    ])
    root.addObject("DefaultAnimationLoop")
    root.addObject("EulerImplicitSolver")
    root.addObject("CGLinearSolver", iterations=120, tolerance=1e-6, threshold=1e-8)
    n = root.addChild("Tofu")
    n.addObject("MechanicalObject", name="dofs")
    n.addObject("RegularGridTopology", name="mesh", nx=NX, ny=NY, nz=NZ,
                xmin=-0.015, xmax=0.015, ymin=-0.015, ymax=0.015, zmin=0.0, zmax=0.020)
    n.addObject("UniformMass", totalMass=0.05)
    n.addObject("TetrahedronFEMForceField", name="fem", youngModulus=1500.0, poissonRatio=0.45, method="large")
    ff = n.addObject(ContactFF(name="contact"))
    Sofa.Simulation.initRoot(root)
    print("init", flush=True)
    traj = []
    records = []

    def step(close, lift, tag):
        p = np.asarray(n.getObject("dofs").position.value)
        f = contact_force(p, close, lift)
        ff.close = close; ff.lift = lift
        Sofa.Simulation.animate(root, root.dt)
        p = np.asarray(n.getObject("dofs").position.value)
        traj.append(p.copy())
        records.append((tag, float(p[:, 2].min()), float(p[:, 2].max()), float(np.max(np.abs(f)))))
        return p

    for i in range(120):
        step(0.0, 0.0, "settle")
    print("settle", records[-1], flush=True)
    for i in range(1, 21):
        step(0.014 * i / 20, 0.0, "close")
    print("close", records[-1], flush=True)
    for i in range(1, 61):
        p = step(0.014, 0.012 * i / 60, "lift")
        if i % 10 == 0:
            print("lift", i, p[:, 2].min(), p[:, 2].max(), flush=True)
    np.savez(ROOT / "artifacts/p2/sofa_grid_grasp.npz", rest=REST, traj=np.asarray(traj), records=np.asarray(records, dtype=object))


if __name__ == "__main__":
    main()
