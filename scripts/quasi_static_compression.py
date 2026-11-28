# -*- coding: utf-8 -*-
"""准静态 iCANN-FEM 约束压缩：固定内部状态求平衡，再推进 iCANN。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def cf_on_flex(m, d, n):
    import mujoco

    out = np.zeros((n, 3))
    for i in range(d.ncon):
        c = d.contact[i]
        if c.geom1 != -1 and c.geom2 != -1:
            continue
        f = np.zeros(6)
        mujoco.mj_contactForce(m, d, i, f)
        R = c.frame.reshape(3, 3)
        fw = R.T @ f[:3]
        if c.geom2 == -1:
            fw = fw
        j = int(np.argmin(np.sum((d.flexvert_xpos - c.pos) ** 2, axis=1)))
        out[j] += fw
    return out


def main():
    import mujoco

    p = argparse.ArgumentParser()
    p.add_argument("--tofu", default="silken")
    p.add_argument("--press", type=float, default=0.003)
    p.add_argument("--inc", type=int, default=30)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--relax", type=float, default=0.02)
    p.add_argument("--k", type=float, default=200.0)
    p.add_argument("--cap", type=float, default=2.0)
    p.add_argument("--dxmax", type=float, default=1e-5)
    p.add_argument("--viewer", action="store_true")
    a = p.parse_args()

    from tofu_sim.sim.icann_fem import ICANNFem

    m = mujoco.MjModel.from_xml_path(str(ROOT / "assets/mujoco/tofu_icann_fem.xml"))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    fem = ICANNFem(a.tofu)
    fem.bind_model(m, d)
    x = fem.rest.copy()
    free = fem.free
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "top")
    mid = m.body_mocapid[bid]
    base = float(m.body_pos[bid, 2])

    viewer = None
    if a.viewer:
        import mujoco.viewer

        viewer = mujoco.viewer.launch_passive(m, d)
        viewer.cam.lookat[:] = [0, 0, 0.005]
        viewer.cam.distance = 0.05
        viewer.cam.azimuth = 45
        viewer.cam.elevation = -20

    dt = a.press / (a.inc * max(a.iters, 1))
    for inc in range(1, a.inc + 1):
        z = base - a.press * inc / a.inc
        cf = np.zeros_like(x)
        it = 0
        for it in range(a.iters):
            d.mocap_pos[mid] = [0, 0, z]
            for j in np.where(free)[0]:
                adr = fem.dofadr[j]
                d.qpos[adr : adr + 3] = x[j] - m.body_pos[fem.bodyid[j]]
            mujoco.mj_forward(m, d)
            cf = cf_on_flex(m, d, len(x))
            np.clip(cf, -a.cap, a.cap, out=cf)
            f, _ = fem.forces_at(x)
            R = f + cf
            if np.max(np.abs(R[free])) < 1e-3:
                break
            dx = a.relax * R[free] / a.k
            np.clip(dx, -a.dxmax, a.dxmax, out=dx)
            x[free] += dx
        f, PK2 = fem.step_positions(x, dt * max(it + 1, 1), cf)
        if viewer is not None:
            for j in np.where(free)[0]:
                adr = fem.dofadr[j]
                d.qpos[adr : adr + 3] = x[j] - m.body_pos[fem.bodyid[j]]
            mujoco.mj_forward(m, d)
            viewer.sync()
        cmean = np.mean([np.diag(c) for c in np.asarray(fem.state.C_prev)], axis=0)
        print(f"inc {inc:02d} lam_top={z:.6g} C={cmean} S33={np.mean(PK2[:, 2, 2]) * fem.norm:.4f} it={it}")
    if viewer is not None:
        viewer.close()


if __name__ == "__main__":
    raise SystemExit(main())
