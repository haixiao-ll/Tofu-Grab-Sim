# -*- coding: utf-8 -*-
"""从 30% 仿射解出发，求上压头接触平衡；验证接触能否保持 λ=0.7。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tofu_sim.sim.run_log import RunLogger  # noqa: E402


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

    from tofu_sim.sim.icann_fem import ICANNFem

    p = argparse.ArgumentParser()
    p.add_argument("--tofu", default="silken")
    p.add_argument("--strain", type=float, default=0.30)
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--relax", type=float, default=0.02)
    p.add_argument("--kfem", type=float, default=200.0)
    p.add_argument("--dxmax", type=float, default=5e-5)
    p.add_argument("--cap", type=float, default=5.0)
    p.add_argument("--dt-inc", type=float, default=0.01)
    p.add_argument("--log-dir", default="artifacts/logs/contact30")
    p.add_argument("--viewer", action="store_true")
    a = p.parse_args()

    log = RunLogger(a.log_dir, f"{a.tofu}_strain{a.strain:.2f}")
    log.event("config", **vars(a))

    m = mujoco.MjModel.from_xml_path(str(ROOT / "assets/mujoco/tofu_icann_fem.xml"))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    fem = ICANNFem(a.tofu)
    fem.bind_model(m, d)
    free = fem.free
    h0 = float(np.max(fem.rest[:, 2]))
    scale = 1.0 - a.strain
    x = fem.rest.copy()
    x[:, 2] *= scale
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "top")
    mid = m.body_mocapid[bid]
    top_z = h0 * scale
    d.mocap_pos[mid] = [0, 0, top_z + 0.0005]

    viewer = None
    if a.viewer:
        import mujoco.viewer

        viewer = mujoco.viewer.launch_passive(m, d)
        viewer.cam.lookat[:] = [0, 0, 0.005]
        viewer.cam.distance = 0.05
        viewer.cam.azimuth = 45
        viewer.cam.elevation = -20

    def eval_state(xx):
        for j in np.where(free)[0]:
            adr = fem.dofadr[j]
            d.qpos[adr : adr + 3] = xx[j] - m.body_pos[fem.bodyid[j]]
        mujoco.mj_forward(m, d)
        cf = cf_on_flex(m, d, len(xx))
        np.clip(cf, -a.cap, a.cap, out=cf)
        fi, _ = fem.forces_at(xx)
        return fi + cf, cf

    R, cf = eval_state(x)
    it = 0
    for it in range(a.iters):
        n0 = float(np.max(np.abs(R[free])))
        log.event("residual", it=it, rmax=n0, ncon=int(d.ncon), cfmax=float(np.max(np.abs(cf))))
        if n0 < 1e-3:
            break
        dx = a.relax * R[free] / a.kfem
        np.clip(dx, -a.dxmax, a.dxmax, out=dx)
        ok = False
        for ls in range(8):
            xt = x.copy()
            xt[free] += dx
            Rt, cft = eval_state(xt)
            if np.max(np.abs(Rt[free])) < n0:
                x, R, cf = xt, Rt, cft
                ok = True
                break
            dx *= 0.5
        if not ok:
            break
    _, PK2 = fem.step_positions(x, a.dt_inc, cf)
    cmean = np.mean([np.diag(c) for c in np.asarray(fem.state.C_prev)], axis=0)
    s33 = float(np.mean(PK2[:, 2, 2]) * fem.norm)
    print(f"strain={a.strain} top_z={top_z:.6g} ncon={d.ncon} it={it} rmax={np.max(np.abs(R[free])):.4g}")
    print(f"C mean={cmean} S33={s33:.4f} kPa")
    log.event("state", C=cmean, S33=s33, it=it, ncon=int(d.ncon), rmax=float(np.max(np.abs(R[free]))))
    log.close()
    if viewer is not None:
        for j in np.where(free)[0]:
            adr = fem.dofadr[j]
            d.qpos[adr : adr + 3] = x[j] - m.body_pos[fem.bodyid[j]]
        mujoco.mj_forward(m, d)
        viewer.sync()
        viewer.close()


if __name__ == "__main__":
    raise SystemExit(main())
