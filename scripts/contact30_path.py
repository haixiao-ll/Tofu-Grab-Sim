# -*- coding: utf-8 -*-
"""30% 接触压缩路径：每个增量用仿射解初始化，再求上压头接触平衡。"""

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
    p.add_argument("--inc", type=int, default=30)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--relax", type=float, default=0.02)
    p.add_argument("--kfem", type=float, default=200.0)
    p.add_argument("--dxmax", type=float, default=5e-5)
    p.add_argument("--cap", type=float, default=5.0)
    p.add_argument("--dt-inc", type=float, default=0.01)
    p.add_argument("--log-dir", default="artifacts/logs/contact_path")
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
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "top")
    mid = m.body_mocapid[bid]

    viewer = None
    if a.viewer:
        import mujoco.viewer

        viewer = mujoco.viewer.launch_passive(m, d)
        viewer.cam.lookat[:] = [0, 0, 0.005]
        viewer.cam.distance = 0.05
        viewer.cam.azimuth = 45
        viewer.cam.elevation = -20

    x = fem.rest.copy()

    def eval_state(xx, ztop):
        d.mocap_pos[mid] = [0, 0, ztop + 0.0005]
        for j in np.where(free)[0]:
            adr = fem.dofadr[j]
            d.qpos[adr : adr + 3] = xx[j] - m.body_pos[fem.bodyid[j]]
        mujoco.mj_forward(m, d)
        cf = cf_on_flex(m, d, len(xx))
        np.clip(cf, -a.cap, a.cap, out=cf)
        fi, _ = fem.forces_at(xx)
        return fi + cf, cf

    for inc in range(1, a.inc + 1):
        scale = 1.0 - a.strain * inc / a.inc
        ztop = h0 * scale
        # 仿射初始化
        x[:, 0] = fem.rest[:, 0]
        x[:, 1] = fem.rest[:, 1]
        x[:, 2] = fem.rest[:, 2] * scale
        R, cf = eval_state(x, ztop)
        it = 0
        for it in range(a.iters):
            n0 = float(np.max(np.abs(R[free])))
            if n0 < 1e-3:
                break
            dx = a.relax * R[free] / a.kfem
            np.clip(dx, -a.dxmax, a.dxmax, out=dx)
            ok = False
            for ls in range(8):
                xt = x.copy()
                xt[free] += dx
                Rt, cft = eval_state(xt, ztop)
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
        finite = bool(np.all(np.isfinite(PK2)) and np.all(np.isfinite(x)))
        rmax = float(np.max(np.abs(R[free])))
        log.event("state", inc=inc, ztop=ztop, C=cmean, S33=s33, it=it, ncon=int(d.ncon), rmax=rmax, finite=finite,
                  cf_sum=cf.sum(axis=0))
        print(f"inc {inc:02d} ztop={ztop:.6g} C33={cmean[2]:.4f} S33={s33:.4f} ncon={d.ncon} rmax={rmax:.3g} finite={finite}")
        if viewer is not None:
            mujoco.mj_forward(m, d)
            viewer.sync()
        if not finite:
            break
    log.close()
    if viewer is not None:
        viewer.close()


if __name__ == "__main__":
    raise SystemExit(main())
