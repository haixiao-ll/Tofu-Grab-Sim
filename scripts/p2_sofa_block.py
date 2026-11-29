# -*- coding: utf-8 -*-
"""最小 SOFA 豆腐 block 场景（无 JAX/forcefield），用于隔离原生崩溃。"""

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


def main():
    m = meshio.read(ROOT / "assets/mujoco/tofu_block_coarse.msh")
    pts = np.asarray(m.points, dtype=float)
    root = Sofa.Core.Node("root")
    root.dt = 0.005
    root.gravity = [0.0, 0.0, -9.81]
    root.addObject("RequiredPlugin", pluginName=[
        "Sofa.Component.StateContainer",
        "Sofa.Component.Mass",
        "Sofa.Component.ODESolver.Backward",
        "Sofa.Component.LinearSolver.Iterative",
    ])
    root.addObject("DefaultAnimationLoop")
    root.addObject("EulerImplicitSolver")
    root.addObject("CGLinearSolver", iterations=50, tolerance=1e-6, threshold=1e-6)
    n = root.addChild("n")
    n.addObject("MechanicalObject", position=pts.tolist())
    n.addObject("UniformMass", totalMass=0.05)
    Sofa.Simulation.initRoot(root)
    print("init", flush=True)
    for i in range(3):
        Sofa.Simulation.animate(root, 0.005)
        print(i, flush=True)


if __name__ == "__main__":
    main()
