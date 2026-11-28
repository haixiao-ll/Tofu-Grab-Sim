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
    p.add_argument("--model", default="assets/mujoco/tofu_icann_fem.xml")
    p.add_argument("--strain", type=float, default=0.30)
    p.add_argument("--inc", type=int, default=30)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--relax", type=float, default=0.02)
    p.add_argument("--kfem", type=float, default=200.0)
    p.add_argument("--dxmax", type=float, default=5e-5)
    p.add_argument("--cap", type=float, default=5.0)
    p.add_argument("--dt-inc", type=float, default=0.01)
    p.add_argument("--log-dir", default="artifacts/logs/contact_path")
    p.add_argument("--render-dir", default="")
    p.add_argument("--fps", type=int, default=10)
    p.add_argument("--show-chamber", action="store_true")
    p.add_argument("--viewer", action="store_true")
    a = p.parse_args()

    log = RunLogger(a.log_dir, f"{a.tofu}_strain{a.strain:.2f}")
    log.event("config", **vars(a))

    m = mujoco.MjModel.from_xml_path(str(ROOT / a.model))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    fem = ICANNFem(a.tofu)
    fem.bind_model(m, d)
    free = fem.free
    h0 = float(np.max(fem.rest[:, 2]))
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "top")
    mid = m.body_mocapid[bid]

    # 视觉：三种豆腐不同颜色；默认隐藏透明多面碰撞腔（保留碰撞）
    TOFU_RGBA = {
        "silken": [0.98, 0.93, 0.80, 1.0],
        "firm": [0.96, 0.86, 0.62, 1.0],
        "extrafirm": [0.90, 0.76, 0.50, 1.0],
    }
    mat_tofu = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_MATERIAL, "tofu_mat")
    mat_chamber = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_MATERIAL, "chamber")
    if mat_tofu >= 0:
        m.mat_rgba[mat_tofu] = TOFU_RGBA[a.tofu]
    if mat_chamber >= 0 and not a.show_chamber:
        m.mat_rgba[mat_chamber] = [0.0, 0.0, 0.0, 0.0]

    viewer = None
    if a.viewer:
        import mujoco.viewer

        viewer = mujoco.viewer.launch_passive(m, d)
        viewer.cam.lookat[:] = [0, 0, 0.0045]
        viewer.cam.distance = 0.032
        viewer.cam.azimuth = 35
        viewer.cam.elevation = -8

    renderer = None
    cam = None
    render_dir = Path(a.render_dir) if a.render_dir else None
    if render_dir is not None:
        render_dir.mkdir(parents=True, exist_ok=True)
        # 视觉：腔体半透明，突出豆腐；接触/物理不变
        for gid in range(m.ngeom):
            gname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gid)
            if a.show_chamber and gname not in ("top_platen", "bottom", "floor"):
                m.geom_rgba[gid, 3] = 0.10
        renderer = mujoco.Renderer(m, height=480, width=640)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [0.0, 0.0, 0.0045]
        cam.distance = 0.026
        cam.azimuth = 35
        cam.elevation = -8

    x = fem.rest.copy()
    traj_x: list[np.ndarray] = [x.copy()]
    traj_pk2: list[np.ndarray] = [np.zeros((len(fem.elem), 3, 3))]
    traj_ztop: list[float] = [float(h0)]

    def set_proxy():
        for j in np.where(free)[0]:
            adr = fem.dofadr[j]
            d.qpos[adr : adr + 3] = x[j] - m.body_pos[fem.bodyid[j]]
        mujoco.mj_forward(m, d)

    if renderer is not None:
        set_proxy()
        renderer.update_scene(d, camera=cam)
        from PIL import Image

        from PIL import Image, ImageDraw

        img0 = Image.fromarray(renderer.render())
        dr0 = ImageDraw.Draw(img0)
        dr0.text((14, 12), f"{a.tofu} tofu   compression 0%", fill=(255, 245, 220))
        dr0.text((14, 30), "C33=1.000   S33=0.00 kPa", fill=(230, 230, 230))
        img0.save(render_dir / "frame_000.png")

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
        traj_x.append(x.copy())
        traj_pk2.append(np.asarray(PK2).copy())
        traj_ztop.append(float(ztop))
        cmean = np.mean([np.diag(c) for c in np.asarray(fem.state.C_prev)], axis=0)
        s33 = float(np.mean(PK2[:, 2, 2]) * fem.norm)
        finite = bool(np.all(np.isfinite(PK2)) and np.all(np.isfinite(x)))
        rmax = float(np.max(np.abs(R[free])))
        log.event("state", inc=inc, ztop=ztop, C=cmean, S33=s33, it=it, ncon=int(d.ncon), rmax=rmax, finite=finite,
                  cf_sum=cf.sum(axis=0))
        print(f"inc {inc:02d} ztop={ztop:.6g} C33={cmean[2]:.4f} S33={s33:.4f} ncon={d.ncon} rmax={rmax:.3g} finite={finite}")
        set_proxy()
        log.event("render_state", inc=inc, flex_zmax=float(d.flexvert_xpos[:, 2].max()),
                  mocap_z=float(d.mocap_pos[mid][2]))
        if renderer is not None:
            renderer.update_scene(d, camera=cam)
            frame = renderer.render()
            from PIL import Image, ImageDraw

            img = Image.fromarray(frame)
            draw = ImageDraw.Draw(img)
            draw.text((14, 12), f"{a.tofu} tofu   compression {100.0*a.strain*inc/a.inc:.0f}%", fill=(255, 245, 220))
            draw.text((14, 30), f"C33={cmean[2]:.3f}   S33={s33:.2f} kPa   ncon={d.ncon}", fill=(230, 230, 230))
            img.save(render_dir / f"frame_{inc:03d}.png")
        if viewer is not None:
            viewer.sync()
        if not finite:
            break
    print(f"DIAG flex z {d.flexvert_xpos[:,2].min():.6g}..{d.flexvert_xpos[:,2].max():.6g} ncon={d.ncon}")
    pen = float(d.flexvert_xpos[:, 2].max() - (d.mocap_pos[mid][2] - 0.0005))
    print(f"DIAG top penetration {pen:.3e} m")
    log.event("penetration", value=pen)
    if renderer is not None:
        renderer.close()
        from PIL import Image

        frames = sorted(render_dir.glob("frame_*.png"))
        if frames:
            imgs = [Image.open(p).convert("RGB") for p in frames]
            imgs[0].save(
                render_dir / "compression.gif",
                save_all=True,
                append_images=imgs[1:],
                duration=max(20, int(1000 / max(a.fps, 1))),
                loop=0,
            )
            before = Image.open(render_dir / "frame_000.png").convert("RGB")
            after = imgs[-1]
            canvas = Image.new("RGB", (before.width * 2, before.height), (20, 20, 20))
            canvas.paste(before, (0, 0))
            canvas.paste(after, (before.width, 0))
            canvas.save(render_dir / "before_after.png")
        np.savez(
            render_dir / "trajectory.npz",
            x=np.stack(traj_x) if traj_x else np.zeros((0, len(x), 3)),
            PK2=np.stack(traj_pk2) if traj_pk2 else np.zeros((0, len(fem.elem), 3, 3)),
            ztop=np.asarray(traj_ztop),
            elems=fem.elem,
            tofu=a.tofu,
            norm=fem.norm,
        )
        np.savez(
            render_dir / "final_state.npz",
            x=x,
            C=np.asarray(fem.state.C_prev),
            PK2=PK2,
            ztop=ztop,
        )
    log.close()
    if viewer is not None:
        viewer.close()


if __name__ == "__main__":
    raise SystemExit(main())
