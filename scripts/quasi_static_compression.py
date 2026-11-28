# -*- coding: utf-8 -*-
"""准静态 iCANN-FEM 约束压缩：固定内部状态求平衡，再推进 iCANN。"""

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

    p = argparse.ArgumentParser()
    p.add_argument("--tofu", default="silken")
    p.add_argument("--press", type=float, default=0.003)
    p.add_argument("--inc", type=int, default=30)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--relax", type=float, default=0.02)
    p.add_argument("--k", type=float, default=200.0)
    p.add_argument("--cap", type=float, default=5.0)
    p.add_argument("--dxmax", type=float, default=1e-5)
    p.add_argument("--dt-inc", type=float, default=0.01)
    p.add_argument("--tol", type=float, default=1e-2)
    p.add_argument("--ls", type=int, default=6)
    p.add_argument("--viewer", action="store_true")
    p.add_argument("--log-dir", default="artifacts/logs/quasi_static")
    a = p.parse_args()
    log = RunLogger(a.log_dir, f"{a.tofu}_p{a.press*1e3:.2f}mm")
    log.event("config", **vars(a))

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

    def residual_at(xx, z, inc=0, it=0, tag=""):
        d.mocap_pos[mid] = [0, 0, z]
        for j in np.where(free)[0]:
            adr = fem.dofadr[j]
            d.qpos[adr : adr + 3] = xx[j] - m.body_pos[fem.bodyid[j]]
        mujoco.mj_forward(m, d)
        cc = cf_on_flex(m, d, len(xx))
        np.clip(cc, -a.cap, a.cap, out=cc)
        ff, _ = fem.forces_at(xx)
        R = ff + cc
        rmax = float(np.max(np.abs(R[free]))) if np.all(np.isfinite(R)) else float("nan")
        log.event(
            "residual", inc=inc, it=it, tag=tag, z=z, ncon=int(d.ncon),
            rmax=rmax, cfmax=float(np.max(np.abs(cc))) if np.all(np.isfinite(cc)) else None,
            fmax=float(np.max(np.abs(ff))) if np.all(np.isfinite(ff)) else None,
            finite=bool(np.all(np.isfinite(R))),
        )
        return R, cc

    for inc in range(1, a.inc + 1):
        z = base - a.press * inc / a.inc
        R, cf = residual_at(x, z, inc, 0, "init")
        it = 0
        for it in range(a.iters):
            n0 = float(np.max(np.abs(R[free])))
            if n0 < a.tol:
                break
            dx = a.relax * R[free] / a.k
            np.clip(dx, -a.dxmax, a.dxmax, out=dx)
            accepted = False
            for ls in range(a.ls):
                xt = x.copy()
                xt[free] += dx
                Rt, cft = residual_at(xt, z, inc, it, f"ls{ls}")
                nt = float(np.max(np.abs(Rt[free])))
                if nt < n0:
                    x = xt
                    R, cf = Rt, cft
                    accepted = True
                    break
                dx *= 0.5
            if not accepted:
                break
        log.event("accepted", inc=inc, it=it, accepted=bool(accepted), rmax=float(np.max(np.abs(R[free]))))
        f, PK2 = fem.step_positions(x, a.dt_inc, cf)
        if viewer is not None:
            for j in np.where(free)[0]:
                adr = fem.dofadr[j]
                d.qpos[adr : adr + 3] = x[j] - m.body_pos[fem.bodyid[j]]
            mujoco.mj_forward(m, d)
            viewer.sync()
        cmean = np.mean([np.diag(c) for c in np.asarray(fem.state.C_prev)], axis=0)
        s33 = float(np.mean(PK2[:, 2, 2]) * fem.norm)
        ok = bool(np.all(np.isfinite(x)) and np.all(np.isfinite(PK2)))
        log.event("state", inc=inc, lam_top=z, C=cmean, S33=s33, it=it, finite=ok,
                  xmax=float(np.max(np.abs(x))) if ok else None)
        if not ok:
            bad = np.where(~np.isfinite(x).all(axis=1))[0][:10]
            log.event("nan", inc=inc, bad_vertices=bad.tolist(), C=cmean, S33=s33)
        print(f"inc {inc:02d} lam_top={z:.6g} C={cmean} S33={s33:.4f} it={it} finite={ok}")
    log.close()
    if viewer is not None:
        viewer.close()


if __name__ == "__main__":
    raise SystemExit(main())
