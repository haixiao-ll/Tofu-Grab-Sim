# -*- coding: utf-8 -*-
"""P2 豆腐方块软体夹取：外部 iCANN-FEM + MuJoCo 夹爪/接触。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tofu_sim.sim.run_log import RunLogger  # noqa: E402


def contact_force(model, data, n_vert):
    import mujoco

    out = np.zeros((n_vert, 3))
    for i in range(data.ncon):
        c = data.contact[i]
        if c.geom1 != -1 and c.geom2 != -1:
            continue
        f = np.zeros(6)
        mujoco.mj_contactForce(model, data, i, f)
        R = c.frame.reshape(3, 3)
        fw = R.T @ f[:3]
        if c.geom1 == -1:
            fw = -fw
        elif c.geom2 == -1:
            fw = fw
        j = int(np.argmin(np.sum((data.flexvert_xpos - c.pos) ** 2, axis=1)))
        out[j] += fw
    return out


def main():
    import mujoco

    from tofu_sim.sim.icann_fem import ICANNFem

    p = argparse.ArgumentParser()
    p.add_argument("--tofu", default="firm", choices=["silken", "firm", "extrafirm"])
    p.add_argument("--model", default="assets/mujoco/p2_finray_tofu.xml")
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--dt", type=float, default=2e-4)
    p.add_argument("--target", type=float, default=0.020)
    p.add_argument("--lift", type=float, default=0.035)
    p.add_argument("--log-dir", default="artifacts/p2/soft")
    a = p.parse_args()

    log = RunLogger(a.log_dir, a.tofu)
    log.event("config", **vars(a))
    m = mujoco.MjModel.from_xml_path(str(ROOT / a.model))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    fem = ICANNFem(a.tofu)
    fem.bind_model(m, d)
    x = fem.rest.copy(); v = np.zeros_like(x)
    free = fem.free
    mass_v = 0.05 / len(x)
    g = np.array([0.0, 0.0, -9.81])

    for i in range(a.steps):
        frac = min(1.0, i / (a.steps * 0.35))
        close = a.target * min(1.0, frac / 0.6)
        lift = a.lift * max(0.0, (frac - 0.7) / 0.3)
        d.ctrl[0] = close; d.ctrl[1] = -close; d.ctrl[2] = lift
        for j in np.where(free)[0]:
            adr = fem.dofadr[j]
            d.qpos[adr:adr+3] = x[j] - m.body_pos[fem.bodyid[j]]
        d.qvel[:] = 0.0
        mujoco.mj_forward(m, d)
        cf = contact_force(m, d, len(x))
        f, PK2 = fem.step_positions(x, a.dt, cf)
        f += mass_v * g
        f -= 0.02 * v
        v[free] += a.dt * f[free] / mass_v
        np.clip(v[free], -0.2, 0.2, out=v[free])
        x[free] += a.dt * v[free]
        if i % 100 == 0:
            cm = np.mean([np.diag(c) for c in np.asarray(fem.state.C_prev)], axis=0)
            print(i, "C", cm, "z", x[:, 2].min(), x[:, 2].max(), "ncon", d.ncon)
            log.event("state", i=i, C=cm, zmin=float(x[:,2].min()), zmax=float(x[:,2].max()),
                      ncon=int(d.ncon), finite=bool(np.all(np.isfinite(x))))
        if not np.all(np.isfinite(x)):
            print("NaN at", i); break
    log.close()


if __name__ == "__main__":
    raise SystemExit(main())
