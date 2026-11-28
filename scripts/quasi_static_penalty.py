# -*- coding: utf-8 -*-
"""准静态 iCANN-FEM + 解析罚接触（刚性压头/腔体）。

不依赖 MuJoCo 的 flex contact force，接触力对顶点连续，便于 Newton/线搜索。
MuJoCo 仍提供压头位姿和 3D 可视化。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tofu_sim.sim.run_log import RunLogger  # noqa: E402


def penalty_contact(x, top_z, k=5000.0, radius=0.0041, cap=5.0):
    f = np.zeros_like(x)
    # 上压头：中心 top_z，半厚 0.5 mm
    zt = top_z - 0.0005
    d = x[:, 2] - zt
    m = d > 0
    f[m, 2] -= k * d[m]
    # 底面：z=0
    d = -x[:, 2]
    m = d > 0
    f[m, 2] += k * d[m]
    # 侧向约束腔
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
    p.add_argument("--press", type=float, default=0.003)
    p.add_argument("--inc", type=int, default=60)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--relax", type=float, default=0.02)
    p.add_argument("--kfem", type=float, default=200.0)
    p.add_argument("--kcontact", type=float, default=5000.0)
    p.add_argument("--dxmax", type=float, default=1e-5)
    p.add_argument("--dt-inc", type=float, default=0.01)
    p.add_argument("--log-dir", default="artifacts/logs/penalty")
    a = p.parse_args()

    log = RunLogger(a.log_dir, f"{a.tofu}_p{a.press*1e3:.2f}mm")
    log.event("config", **vars(a))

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

    def residual(xx, z, inc, it, tag):
        fc = penalty_contact(xx, z, k=a.kcontact, cap=5.0)
        fi, _ = fem.forces_at(xx)
        R = fi + fc
        rmax = float(np.max(np.abs(R[free]))) if np.all(np.isfinite(R)) else float("nan")
        log.event("residual", inc=inc, it=it, tag=tag, rmax=rmax,
                  fc=float(np.max(np.abs(fc))), finite=bool(np.all(np.isfinite(R))))
        return R, fc

    for inc in range(1, a.inc + 1):
        z = base - a.press * inc / a.inc
        R, fc = residual(x, z, inc, 0, "init")
        it = 0
        for it in range(a.iters):
            n0 = float(np.max(np.abs(R[free])))
            if n0 < 1e-2:
                break
            dx = a.relax * R[free] / a.kfem
            np.clip(dx, -a.dxmax, a.dxmax, out=dx)
            ok = False
            for ls in range(6):
                xt = x.copy()
                xt[free] += dx
                Rt, fct = residual(xt, z, inc, it, f"ls{ls}")
                if np.max(np.abs(Rt[free])) < n0:
                    x, R, fc = xt, Rt, fct
                    ok = True
                    break
                dx *= 0.5
            if not ok:
                break
        _, PK2 = fem.step_positions(x, a.dt_inc, fc)
        cmean = np.mean([np.diag(c) for c in np.asarray(fem.state.C_prev)], axis=0)
        s33 = float(np.mean(PK2[:, 2, 2]) * fem.norm)
        finite = bool(np.all(np.isfinite(PK2)) and np.all(np.isfinite(x)))
        C = np.asarray(fem.state.C_prev)
        diag = {}
        if finite:
            eig = np.linalg.eigvalsh(C)
            pk = np.linalg.norm(PK2, axis=(1, 2))
            imax = int(np.argmax(pk))
            imin = int(np.argmin(eig[:, 0]))
            diag = {
                "cmin": float(np.min(eig[:, 0])),
                "cmax": float(np.max(eig[:, 2])),
                "pkmax": float(pk[imax]),
                "tet_pk": imax,
                "tet_cmin": imin,
                "tet_cmin_verts": fem.elem[imin].tolist(),
            }
        log.event("state", inc=inc, C=cmean, S33=s33, it=it, finite=finite, **diag)
        print(f"inc {inc:02d} C33={cmean[2]:.4f} S33={s33:.4f} it={it} finite={finite}")
        if not finite:
            break
    log.close()


if __name__ == "__main__":
    raise SystemExit(main())
