# -*- coding: utf-8 -*-
"""P2 解析指垫接触：iCANN-FEM 豆腐 + 两侧平面指垫罚接触 + 桌面。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tofu_sim.sim.run_log import RunLogger  # noqa: E402


def main():
    import mujoco

    from tofu_sim.sim.icann_fem import ICANNFem

    p = argparse.ArgumentParser()
    p.add_argument("--tofu", default="firm", choices=["silken", "firm", "extrafirm"])
    p.add_argument("--target", type=float, default=0.014)
    p.add_argument("--lift", type=float, default=0.015)
    p.add_argument("--inc", type=int, default=5)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--relax", type=float, default=0.02)
    p.add_argument("--kfem", type=float, default=200.0)
    p.add_argument("--kn", type=float, default=2000.0)
    p.add_argument("--mu", type=float, default=1.2)
    p.add_argument("--dxmax", type=float, default=2e-5)
    p.add_argument("--dt-inc", type=float, default=0.005)
    p.add_argument("--log-dir", default="artifacts/p2/analytic")
    a = p.parse_args()

    log = RunLogger(a.log_dir, f"{a.tofu}_analytic")
    log.event("config", **vars(a))
    m = mujoco.MjModel.from_xml_path(str(ROOT / "assets/mujoco/p2_finray_tofu_coarse.xml"))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    # 关掉 MuJoCo 自身接触；P2 软体接触全部解析
    m.geom_contype[:] = 0
    m.geom_conaffinity[:] = 0
    fem = ICANNFem(a.tofu)
    fem.bind_model(m, d)
    x = fem.rest.copy()
    free = fem.free
    mass = 0.05 / len(x)
    g = np.array([0.0, 0.0, -9.81])

    def contact_forces(xx, close, lift):
        f = np.zeros_like(xx)
        z = xx[:, 2]
        # 桌面
        below = z < 0
        f[below, 2] += -a.kn * z[below]
        # 两侧指垫：把总法向/摩擦均布到近表面带，避免只拉几个节点
        xl = -0.028 + close + 0.0044
        xr = 0.028 - close - 0.0044
        band = (z > -0.001) & (z < 0.021)
        left_band = band & (xx[:, 0] < xl + 0.0030)
        right_band = band & (xx[:, 0] > xr - 0.0030)
        if np.any(left_band):
            pen = max(0.0, xl - float(np.min(xx[left_band, 0])))
            n = a.kn * pen
            nn = n / np.sum(left_band)
            f[left_band, 0] += nn
            if lift > 0:
                f[left_band, 2] += min(a.mu * n, 3.0) / np.sum(left_band)
        if np.any(right_band):
            pen = max(0.0, float(np.max(xx[right_band, 0])) - xr)
            n = a.kn * pen
            nn = n / np.sum(right_band)
            f[right_band, 0] -= nn
            if lift > 0:
                f[right_band, 2] += min(a.mu * n, 3.0) / np.sum(right_band)
        return np.clip(f, -100, 100)

    def eval_state(xx, close, lift):
        for j in np.where(free)[0]:
            adr = fem.dofadr[j]
            d.qpos[adr:adr+3] = xx[j] - m.body_pos[fem.bodyid[j]]
        d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "left_slide")]] = close
        d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "right_slide")]] = -close
        d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "lift")]] = lift
        mujoco.mj_forward(m, d)
        fi, _ = fem.forces_at(xx)
        return fi + contact_forces(xx, close, lift) + mass * g

    def solve(close, lift):
        R = eval_state(x, close, lift)
        it = 0
        for it in range(a.iters):
            n0 = float(np.max(np.abs(R[free])))
            if n0 < 1e-3:
                break
            dx = a.relax * R[free] / a.kfem
            np.clip(dx, -a.dxmax, a.dxmax, out=dx)
            x[free] += dx
            R = eval_state(x, close, lift)
        return R, it

    # settle
    R, it = solve(0.0, 0.0)
    print("settle", x[:,2].min(), x[:,2].max(), "it", it)
    for i in range(1, a.inc + 1):
        close = a.target * i / a.inc
        R, it = solve(close, 0.0)
        fem.step_positions(x, a.dt_inc, contact_forces(x, close, 0.0))
        print("close", i, "z", x[:,2].min(), x[:,2].max(), "it", it)
    for i in range(1, a.inc + 1):
        lift = a.lift * i / a.inc
        R, it = solve(a.target, lift)
        fem.step_positions(x, a.dt_inc, contact_forces(x, a.target, lift))
        print("lift", i, "z", x[:,2].min(), x[:,2].max(), "it", it)
        log.event("lift", inc=i, lift=lift, zmin=float(x[:,2].min()), zmax=float(x[:,2].max()))
    log.close()


if __name__ == "__main__":
    raise SystemExit(main())
