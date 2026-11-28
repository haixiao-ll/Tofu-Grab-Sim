# -*- coding: utf-8 -*-
"""Newton-Krylov 准静态 iCANN-FEM 接触求解（原型）。

残差 R(x)=f_int(x)+f_contact(x)，内部状态固定；用 scipy Krylov 求 J dx=-R。
"""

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


def main() -> int:
    import mujoco
    from scipy.optimize import root

    from tofu_sim.sim.icann_fem import ICANNFem

    p = argparse.ArgumentParser()
    p.add_argument("--tofu", default="silken")
    p.add_argument("--press", type=float, default=0.0005)
    p.add_argument("--inc", type=int, default=5)
    p.add_argument("--maxiter", type=int, default=40)
    p.add_argument("--cap", type=float, default=5.0)
    p.add_argument("--dt-inc", type=float, default=0.01)
    p.add_argument("--log-dir", default="artifacts/logs/newton")
    a = p.parse_args()

    log = RunLogger(a.log_dir, f"newton_{a.tofu}_p{a.press*1e3:.2f}mm")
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

    calls = 0

    def residual_free(y, z, inc):
        nonlocal calls
        x[free] = y
        d.mocap_pos[mid] = [0, 0, z]
        for j in np.where(free)[0]:
            adr = fem.dofadr[j]
            d.qpos[adr : adr + 3] = x[j] - m.body_pos[fem.bodyid[j]]
        mujoco.mj_forward(m, d)
        cf = cf_on_flex(m, d, len(x))
        np.clip(cf, -a.cap, a.cap, out=cf)
        f, _ = fem.forces_at(x)
        R = f + cf
        calls += 1
        rmax = float(np.max(np.abs(R[free]))) if np.all(np.isfinite(R)) else float("nan")
        log.event("residual", inc=inc, call=calls, ncon=int(d.ncon), rmax=rmax,
                  cfmax=float(np.max(np.abs(cf))) if np.all(np.isfinite(cf)) else None,
                  finite=bool(np.all(np.isfinite(R))))
        return R[free], cf

    for inc in range(1, a.inc + 1):
        z = base - a.press * inc / a.inc
        log.event("increment_start", inc=inc, z=z)

        def cb(xk, fk):
            n = float(np.max(np.abs(fk))) if np.all(np.isfinite(fk)) else float("nan")
            log.event("newton_iter", inc=inc, rmax=n, n=int(len(xk)))

        sol = root(
            lambda y: residual_free(y, z, inc)[0],
            x[free].copy(),
            method="krylov",
            callback=cb,
            options={"maxiter": a.maxiter, "fatol": 1e-3, "xatol": 1e-8, "disp": False},
        )
        x[free] = sol.x
        R, cf = residual_free(sol.x, z, inc)
        log.event("increment_end", inc=inc, success=bool(sol.success), status=int(sol.status),
                  message=str(sol.message), rmax=float(np.max(np.abs(R))))
        if not sol.success and not np.all(np.isfinite(R)):
            break
        f, PK2 = fem.step_positions(x, a.dt_inc, cf)
        cmean = np.mean([np.diag(c) for c in np.asarray(fem.state.C_prev)], axis=0)
        s33 = float(np.mean(PK2[:, 2, 2]) * fem.norm)
        log.event("state", inc=inc, C=cmean, S33=s33, finite=bool(np.all(np.isfinite(PK2))))
        print(f"inc {inc:02d} success={sol.success} rmax={np.max(np.abs(R)):.4g} C33={cmean[2]:.4f} S33={s33:.4f}")
    log.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
