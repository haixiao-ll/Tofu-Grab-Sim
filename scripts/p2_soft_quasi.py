# -*- coding: utf-8 -*-
"""P2 准静态豆腐方块夹取：外部 iCANN-FEM + MuJoCo 夹爪/桌面接触。"""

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
        if c.geom1 == -1:
            fw = -fw
        elif c.geom2 == -1:
            fw = fw
        j = int(np.argmin(np.sum((d.flexvert_xpos - c.pos) ** 2, axis=1)))
        out[j] += fw
    return out


def main():
    import mujoco

    from tofu_sim.sim.icann_fem import ICANNFem

    p = argparse.ArgumentParser()
    p.add_argument("--tofu", default="firm", choices=["silken", "firm", "extrafirm"])
    p.add_argument("--target", type=float, default=0.020)
    p.add_argument("--lift", type=float, default=0.015)
    p.add_argument("--inc", type=int, default=10)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--relax", type=float, default=0.01)
    p.add_argument("--kfem", type=float, default=200.0)
    p.add_argument("--dxmax", type=float, default=2e-5)
    p.add_argument("--dt-inc", type=float, default=0.005)
    p.add_argument("--log-dir", default="artifacts/p2/quasi")
    a = p.parse_args()

    log = RunLogger(a.log_dir, f"{a.tofu}_soft")
    log.event("config", **vars(a))
    m = mujoco.MjModel.from_xml_path(str(ROOT / "assets/mujoco/p2_finray_tofu_coarse.xml"))
    d = mujoco.MjData(m)
    # 只让最下端指垫参与碰撞，避免上/中段指垫压豆腐顶面
    for gid in (2, 4, 8, 10):
        m.geom_contype[gid] = 0
        m.geom_conaffinity[gid] = 0
    mujoco.mj_forward(m, d)
    fem = ICANNFem(a.tofu)
    fem.bind_model(m, d)
    x = fem.rest.copy()
    free = fem.free
    mass = 0.05 / len(x)
    g = np.array([0.0, 0.0, -9.81])
    jl = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "left_slide")
    jr = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "right_slide")
    jz = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "lift")
    al = m.jnt_qposadr[jl]; ar = m.jnt_qposadr[jr]; az = m.jnt_qposadr[jz]

    def contact_info():
        import mujoco as mj
        cnt = 0; fsum = np.zeros(3)
        for i in range(d.ncon):
            c = d.contact[i]
            if c.geom1 == -1 or c.geom2 == -1:
                f = np.zeros(6); mj.mj_contactForce(m, d, i, f); R = c.frame.reshape(3,3)
                fsum += R.T @ f[:3]; cnt += 1
        return cnt, fsum

    def eval_state(xx, close, lift):
        d.qpos[al] = close; d.qpos[ar] = -close; d.qpos[az] = lift
        for j in np.where(free)[0]:
            adr = fem.dofadr[j]
            d.qpos[adr:adr+3] = xx[j] - m.body_pos[fem.bodyid[j]]
        mujoco.mj_forward(m, d)
        cf = cf_on_flex(m, d, len(xx))
        np.clip(cf, -5.0, 5.0, out=cf)
        fi, _ = fem.forces_at(xx)
        R = fi + cf + mass * g
        return R, cf

    def solve(close, lift, inc, iters):
        R, cf = eval_state(x, close, lift)
        it = 0
        for it in range(iters):
            n0 = float(np.max(np.abs(R[free])))
            if n0 < 1e-3:
                break
            dx = a.relax * R[free] / a.kfem
            np.clip(dx, -a.dxmax, a.dxmax, out=dx)
            ok = False
            for _ in range(6):
                xt = x.copy(); xt[free] += dx
                Rt, cft = eval_state(xt, close, lift)
                if np.max(np.abs(Rt[free])) < n0:
                    x[:] = xt; R, cf = Rt, cft; ok = True; break
                dx *= 0.5
            if not ok:
                break
        return R, cf, it

    # 1) 自重沉降
    R, cf, it = solve(0.0, 0.0, 0, a.iters)
    fem.step_positions(x, a.dt_inc, cf)
    print("settle", "z", x[:, 2].min(), x[:, 2].max(), "it", it,
          "C", np.mean([np.diag(c) for c in np.asarray(fem.state.C_prev)], axis=0),
          "flex contacts", contact_info(), "lift q", d.qpos[az])
    # 2) 闭合
    for i in range(1, a.inc + 1):
        R, cf, it = solve(a.target * i / a.inc, 0.0, i, a.iters)
        fem.step_positions(x, a.dt_inc, cf)
        cm = np.mean([np.diag(c) for c in np.asarray(fem.state.C_prev)], axis=0)
        log.event("close", inc=i, close=a.target*i/a.inc, zmin=float(x[:,2].min()),
                  zmax=float(x[:,2].max()), it=it, C=cm, ncon=int(d.ncon))
        print("close", i, "C", cm, "z", x[:,2].min(), x[:,2].max(), "ncon", d.ncon, "it", it,
              "flex contacts", contact_info(), "lift q", d.qpos[az], "car", d.qpos[al], d.qpos[ar])
    # 3) 提升
    for i in range(1, a.inc + 1):
        R, cf, it = solve(a.target, a.lift * i / a.inc, i, a.iters)
        fem.step_positions(x, a.dt_inc, cf)
        cm = np.mean([np.diag(c) for c in np.asarray(fem.state.C_prev)], axis=0)
        log.event("lift", inc=i, lift=a.lift*i/a.inc, zmin=float(x[:,2].min()),
                  zmax=float(x[:,2].max()), it=it, C=cm, ncon=int(d.ncon))
        print("lift", i, "C", cm, "z", x[:,2].min(), x[:,2].max(), "ncon", d.ncon, "it", it,
              "flex contacts", contact_info(), "lift q", d.qpos[az], "car", d.qpos[al], d.qpos[ar])
        if i == a.inc:
            for k in range(min(d.ncon, 20)):
                c = d.contact[k]
                if (c.geom1 == -1 or c.geom2 == -1) and (c.geom1 not in (-1, 0) or c.geom2 not in (-1, 0)):
                    f = np.zeros(6); mujoco.mj_contactForce(m, d, k, f)
                    print("  finger contact", c.geom1, c.geom2, "pos", np.round(c.pos, 4), "normal", np.round(c.frame[:3], 3), "f", np.round(f[:3], 3))
        if not np.all(np.isfinite(x)):
            break
    log.close()


if __name__ == "__main__":
    raise SystemExit(main())
