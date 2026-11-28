# -*- coding: utf-8 -*-
"""混合架构：外部 iCANN-FEM + MuJoCo 运动学碰撞代理。

- MuJoCo flex 顶点作为“碰撞代理/视觉网格”：每步由 FEM 位置写入 qpos；
- MuJoCo 计算压头/腔体/底面接触，接触力回传给 FEM；
- FEM 用 iCANN 本构推进内部状态和顶点位置；
- 机械臂/夹爪/压头仍由 MuJoCo 刚体负责，可用内置 viewer 查看。

用法：
  python scripts/hybrid_compression.py --steps 500            # 无窗口
  python scripts/hybrid_compression.py --steps 500 --viewer   # MuJoCo 内置 3D
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def contact_forces_on_flex(model, data, n_vert: int) -> np.ndarray:
    import mujoco

    out = np.zeros((n_vert, 3))
    if data.ncon == 0:
        return out
    # 最近顶点查找（接触点附近）
    verts = np.asarray(data.flexvert_xpos)
    for i in range(data.ncon):
        c = data.contact[i]
        if c.geom1 != -1 and c.geom2 != -1:
            continue
        f = np.zeros(6)
        mujoco.mj_contactForce(model, data, i, f)
        R = c.frame.reshape(3, 3)
        fw = R.T @ f[:3]
        # 力作用在 geom1 上；flex 在 geom2 时取反
        if c.geom2 == -1:
            fw = fw
        d = np.sum((verts - c.pos) ** 2, axis=1)
        j = int(np.argmin(d))
        out[j] += fw
    return out


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--tofu", choices=["silken", "firm", "extrafirm"], default="silken")
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--press", type=float, default=0.0003)
    p.add_argument("--viewer", action="store_true")
    p.add_argument("--substeps", type=int, default=10)
    p.add_argument("--damping", type=float, default=0.01)
    p.add_argument("--vmax", type=float, default=0.2)
    p.add_argument("--cf-cap", type=float, default=1.0)
    args = p.parse_args()

    import mujoco
    from tofu_sim.sim.icann_fem import ICANNFem

    model = mujoco.MjModel.from_xml_path(str(ROOT / "assets/mujoco/tofu_icann_fem.xml"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    fem = ICANNFem(args.tofu)
    fem.bind_model(model, data)
    n_vert = len(fem.rest)
    mass = 0.05 / n_vert
    v = np.zeros((n_vert, 3))
    dt = float(model.opt.timestep)
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "top")
    mid = model.body_mocapid[bid]
    base_z = float(model.body_pos[bid, 2])

    viewer = None
    if args.viewer:
        import mujoco.viewer

        viewer = mujoco.viewer.launch_passive(model, data)
        viewer.cam.lookat[:] = [0.0, 0.0, 0.005]
        viewer.cam.distance = 0.05
        viewer.cam.azimuth = 45.0
        viewer.cam.elevation = -20.0

    x = fem.rest.copy()
    for step in range(args.steps):
        # 1) MuJoCo 压头位移
        frac = min(1.0, step / max(args.steps * 0.5, 1))
        data.mocap_pos[mid] = [0.0, 0.0, base_z - args.press * frac]
        # 2) 把 FEM 当前顶点写进 MuJoCo 碰撞代理
        for j in np.where(fem.free)[0]:
            adr = fem.dofadr[j]
            data.qpos[adr : adr + 3] = x[j] - model.body_pos[fem.bodyid[j]]
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)
        # 3) MuJoCo 接触（压头/腔体/底面）
        mujoco.mj_step(model, data)
        cf = contact_forces_on_flex(model, data, n_vert)
        if args.cf_cap > 0:
            np.clip(cf, -args.cf_cap, args.cf_cap, out=cf)
        # 4) FEM 子步：一个 MuJoCo step 内推进 substeps 次
        free = fem.free
        dt_sub = dt / max(args.substeps, 1)
        for _ in range(max(args.substeps, 1)):
            f, PK2 = fem.step_positions(x, dt_sub, cf)
            f -= args.damping * v
            v[free] += dt_sub * f[free] / mass
            np.clip(v[free], -args.vmax, args.vmax, out=v[free])
            x[free] += dt_sub * v[free]
        # 5) 写回代理
        for j in np.where(fem.free)[0]:
            adr = fem.dofadr[j]
            data.qpos[adr : adr + 3] = x[j] - model.body_pos[fem.bodyid[j]]
        mujoco.mj_forward(model, data)
        if viewer is not None and step % 2 == 0:
            viewer.sync()

    cmean = np.mean([np.diag(c) for c in np.asarray(fem.state.C_prev)], axis=0)
    s11 = float(np.mean(PK2[:, 0, 0])) * fem.norm
    s33 = float(np.mean(PK2[:, 2, 2])) * fem.norm
    print(f"steps={args.steps} ncon={data.ncon} C mean={cmean}")
    print(f"S11={s11:.4f} kPa  S33={s33:.4f} kPa")
    print(f"top z={data.mocap_pos[mid][2]:.6g} flex z range={x[:,2].min():.6g}..{x[:,2].max():.6g}")
    if viewer is not None:
        viewer.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
