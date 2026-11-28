# -*- coding: utf-8 -*-
"""位移控制平板压缩（P1 材料试验）：上表面 z 给定，底面 pinned，侧向腔体罚接触。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tofu_sim.sim.run_log import RunLogger  # noqa: E402


def chamber_force(x, k=5000.0, radius=0.0041, cap=5.0):
    f = np.zeros_like(x)
    r = np.sqrt(x[:, 0] ** 2 + x[:, 1] ** 2)
    d = r - radius
    m = d > 0
    if np.any(m):
        f[m, 0] -= k * d[m] * x[m, 0] / np.maximum(r[m], 1e-12)
        f[m, 1] -= k * d[m] * x[m, 1] / np.maximum(r[m], 1e-12)
    return np.clip(f, -cap, cap)


def main():
    import mujoco

    from tofu_sim.sim.icann_fem import ICANNFem

    p = argparse.ArgumentParser()
    p.add_argument("--tofu", default="silken")
    p.add_argument("--model", default="assets/mujoco/tofu_icann_fem.xml")
    p.add_argument("--strain", type=float, default=0.30)
    p.add_argument("--inc", type=int, default=30)
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--relax", type=float, default=0.02)
    p.add_argument("--kfem", type=float, default=200.0)
    p.add_argument("--dxmax", type=float, default=5e-5)
    p.add_argument("--tol", type=float, default=1e-4)
    p.add_argument("--dt-inc", type=float, default=0.01)
    p.add_argument("--log-dir", default="artifacts/logs/platen")
    p.add_argument("--affine", action="store_true")
    p.add_argument("--viewer", action="store_true")
    a = p.parse_args()

    log = RunLogger(a.log_dir, f"{a.tofu}_strain{a.strain:.2f}")
    log.event("config", **vars(a))

    m = mujoco.MjModel.from_xml_path(str(ROOT / a.model))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    fem = ICANNFem(a.tofu)
    fem.bind_model(m, d)
    x = fem.rest.copy()
    free = fem.free
    top = np.where(fem.rest[:, 2] > 0.00999)[0]
    h0 = float(np.max(fem.rest[:, 2]))

    viewer = None
    if a.viewer:
        import mujoco.viewer

        viewer = mujoco.viewer.launch_passive(m, d)
        viewer.cam.lookat[:] = [0, 0, 0.005]
        viewer.cam.distance = 0.05
        viewer.cam.azimuth = 45
        viewer.cam.elevation = -20

    def set_proxy():
        for j in np.where(free)[0]:
            adr = fem.dofadr[j]
            d.qpos[adr : adr + 3] = x[j] - m.body_pos[fem.bodyid[j]]
        mujoco.mj_forward(m, d)

    for inc in range(1, a.inc + 1):
        ztop = h0 * (1.0 - a.strain * inc / a.inc)
        if a.affine:
            scale = ztop / h0
            x[:, 0] = fem.rest[:, 0]
            x[:, 1] = fem.rest[:, 1]
            x[:, 2] = fem.rest[:, 2] * scale
        x[top, 2] = ztop
        x[top, 0] = fem.rest[top, 0]
        x[top, 1] = fem.rest[top, 1]
        fc = chamber_force(x)
        fi, _ = fem.forces_at(x)
        R = fi + fc
        it = 0
        for it in range(a.iters):
            n0 = float(np.max(np.abs(R[free])))
            if n0 < a.tol:
                break
            dx = a.relax * R[free] / a.kfem
            np.clip(dx, -a.dxmax, a.dxmax, out=dx)
            xt = x.copy()
            xt[free] += dx
            if a.affine:
                xt[:, 2] = fem.rest[:, 2] * (ztop / h0)
            xt[top, 2] = ztop
            xt[top, 0] = fem.rest[top, 0]
            xt[top, 1] = fem.rest[top, 1]
            fct = chamber_force(xt)
            fit, _ = fem.forces_at(xt)
            Rt = fit + fct
            if np.max(np.abs(Rt[free])) < n0:
                x, R, fc = xt, Rt, fct
            else:
                break
        fi, PK2 = fem.step_positions(x, a.dt_inc, fc)
        cmean = np.mean([np.diag(c) for c in np.asarray(fem.state.C_prev)], axis=0)
        s33 = float(np.mean(PK2[:, 2, 2]) * fem.norm)
        finite = bool(np.all(np.isfinite(PK2)) and np.all(np.isfinite(x)))
        log.event("state", inc=inc, C=cmean, S33=s33, it=it, finite=finite)
        print(f"inc {inc:02d} ztop={ztop:.6g} C33={cmean[2]:.4f} S33={s33:.4f} it={it} finite={finite}")
        if viewer is not None:
            set_proxy()
            viewer.sync()
        if not finite:
            break
    log.close()
    if viewer is not None:
        viewer.close()


if __name__ == "__main__":
    raise SystemExit(main())
