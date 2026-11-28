# -*- coding: utf-8 -*-
"""用 gmsh 圆柱 tet 网格搭建 MuJoCo 约束压缩场景（冒烟）。"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def build_xml(young: float, poisson: float, damping: float, n_wall: int = 16,
              timestep: float = 1e-5, integrator: str = "Euler", kp: float = 50000) -> str:
    R, H, wall_t = 0.004, 0.010, 0.0005
    walls = []
    for j in range(n_wall):
        th = 2 * np.pi * j / n_wall
        half_tan = R * np.tan(np.pi / n_wall) * 1.15
        x = (R + 0.0002 + wall_t / 2) * np.cos(th)
        y = (R + 0.0002 + wall_t / 2) * np.sin(th)
        walls.append(
            f'<geom type="box" size="{wall_t/2:.6g} {half_tan:.6g} {H/2:.6g}" '
            f'pos="{x:.6g} {y:.6g} {H/2:.6g}" euler="0 0 {np.degrees(th):.6g}" '
            'contype="1" conaffinity="1" friction="0.6 0.005 0.0001" solref="0.05 1" solimp="0.8 0.9 0.001"/>'
        )
    return f"""<mujoco model="tofu_cyl_confined_compression_gmsh">
  <size memory="512M"/>
  <option timestep="{timestep}" gravity="0 0 0" integrator="{integrator}" cone="elliptic"/>
  <compiler angle="degree"/>
  <worldbody>
    <geom name="bottom" type="box" size="0.006 0.006 0.0005" pos="0 0 -0.0007"
          contype="1" conaffinity="1" friction="0.6 0.005 0.0001" solref="0.05 1" solimp="0.8 0.9 0.001"/>
    {''.join(walls)}
    <body name="top" pos="0 0 {H + 0.0007:.6g}">
      <joint name="top_slide" type="slide" axis="0 0 1" range="-0.004 0.001" damping="0.05"/>
      <geom name="top_platen" type="box" size="0.005 0.005 0.0005" mass="0.05"
            contype="1" conaffinity="1" friction="0.6 0.005 0.0001" solref="0.05 1" solimp="0.8 0.9 0.001"/>
    </body>
    <flexcomp name="tofu" type="gmsh" file="tofu_cyl.msh" dim="3"
              mass="0.0005" radius="0.0001" pos="0 0 0">
      <elasticity young="{young:.6g}" poisson="{poisson:.6g}" damping="{damping:.6g}"/>
      <contact friction="0.6" contype="1" conaffinity="1"
               solref="0.05 1" solimp="0.8 0.9 0.001"/>
    </flexcomp>
  </worldbody>
  <actuator>
    <position name="top_press" joint="top_slide" kp="{kp}" dampratio="1"/>
  </actuator>
</mujoco>"""


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="assets/mujoco/tofu_cyl_compression_gmsh.xml")
    p.add_argument("--young", type=float, default=26000)
    p.add_argument("--poisson", type=float, default=0.45)
    p.add_argument("--damping", type=float, default=10)
    p.add_argument("--press", type=float, default=0.0005)
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--timestep", type=float, default=1e-5)
    p.add_argument("--integrator", default="Euler")
    p.add_argument("--kp", type=float, default=50000)
    args = p.parse_args()

    import mujoco

    xml = build_xml(args.young, args.poisson, args.damping, timestep=args.timestep, integrator=args.integrator, kp=args.kp)
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(xml, encoding="utf-8")

    model = mujoco.MjModel.from_xml_path(str(out))
    data = mujoco.MjData(model)
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "top_slide")
    dt = float(model.opt.timestep)
    ramp_s = max(0.01, args.steps * dt * 0.5)
    for i in range(args.steps):
        frac = min(1.0, i * dt / ramp_s)
        data.ctrl[0] = -args.press * frac
        mujoco.mj_step(model, data)
    print(f"nflex={model.nflex} nvert={model.nflexvert} nelem={model.nflexelem} nv={model.nv}")
    print(f"ncon={data.ncon} qpos_top={data.qpos[model.jnt_qposadr[jid]]:.6g}")
    print(f"max|qacc|={np.max(np.abs(data.qacc)):.4g} max|qvel|={np.max(np.abs(data.qvel)):.4g}")
    print(f"finite={np.all(np.isfinite(data.qpos))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
