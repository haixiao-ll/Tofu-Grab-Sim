# -*- coding: utf-8 -*-
"""生成 MuJoCo 圆柱约束压缩场景（P1 冒烟）。

结构：
- flexcomp type="direct"：φ8×10 mm 圆柱 tet 网格，底面 pinned；
- 16 块刚性壁围成内径 8 mm 的约束腔；
- 上下刚性压头；上压头 slide joint 下压。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tofu_sim.assets.cylinder_mesh import make_cylinder_tet  # noqa: E402


def _fmt(a) -> str:
    return " ".join(f"{x:.7g}" for x in np.asarray(a).reshape(-1))


def build_xml(
    diameter_m: float,
    height_m: float,
    n_theta: int,
    n_r: int,
    n_z: int,
    young: float,
    poisson: float,
    damping: float,
    n_wall: int = 16,
) -> tuple[str, int]:
    verts, tets = make_cylinder_tet(diameter_m, height_m, n_theta, n_r, n_z)
    n_bottom = 1 + n_r * n_theta
    pins = " ".join(str(i) for i in range(n_bottom))

    R = diameter_m / 2.0
    wall_t = 0.0005
    wall_h = height_m
    walls = []
    for j in range(n_wall):
        th = 2 * np.pi * j / n_wall
        # 每块壁的切向半长，留一点重叠避免缝
        half_tan = R * np.tan(np.pi / n_wall) * 1.15
        # 内径留 0.2 mm 接触半径余量，避免初始穿透
        x = (R + 0.0002 + wall_t / 2) * np.cos(th)
        y = (R + 0.0002 + wall_t / 2) * np.sin(th)
        walls.append(
            f'<geom type="box" size="{wall_t/2:.6g} {half_tan:.6g} {wall_h/2:.6g}" '
            f'pos="{x:.6g} {y:.6g} {wall_h/2:.6g}" euler="0 0 {np.degrees(th):.6g}" '
            'contype="1" conaffinity="1" friction="0.6 0.005 0.0001"/>'
        )

    xml = f"""<mujoco model="tofu_cyl_confined_compression">
  <option timestep="2e-5" gravity="0 0 0" integrator="Euler" cone="elliptic"/>
  <compiler angle="degree"/>
  <worldbody>
    <geom name="bottom" type="box" size="0.006 0.006 0.0005" pos="0 0 -0.0007"
          contype="1" conaffinity="1" friction="0.6 0.005 0.0001"/>
    {''.join(walls)}
    <body name="top" pos="0 0 {height_m + 0.0007:.6g}">
      <joint name="top_slide" type="slide" axis="0 0 1" range="-0.004 0.001" damping="0.05"/>
      <geom name="top_platen" type="box" size="0.005 0.005 0.0005" mass="0.05"
            contype="1" conaffinity="1" friction="0.6 0.005 0.0001"/>
    </body>
    <flexcomp name="tofu" type="direct" dim="3"
              point="{_fmt(verts)}" element="{_fmt(tets)}"
              mass="0.0005" radius="0.0001" pos="0 0 0">
      <elasticity young="{young:.6g}" poisson="{poisson:.6g}" damping="{damping:.6g}"/>
      <contact friction="0.6" contype="1" conaffinity="1"/>
      <pin id="{pins}"/>
    </flexcomp>
  </worldbody>
  <actuator>
    <position name="top_press" joint="top_slide" kp="5000" dampratio="1"/>
  </actuator>
</mujoco>"""
    return xml, n_bottom


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="assets/mujoco/tofu_cyl_compression.xml")
    p.add_argument("--young", type=float, default=26000.0)
    p.add_argument("--poisson", type=float, default=0.45)
    p.add_argument("--damping", type=float, default=1.0)
    p.add_argument("--n-theta", type=int, default=12)
    p.add_argument("--n-r", type=int, default=2)
    p.add_argument("--n-z", type=int, default=6)
    p.add_argument("--press", type=float, default=0.001, help="上压头下压量 [m]")
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--n-wall", type=int, default=16)
    args = p.parse_args()

    import mujoco

    xml, n_bottom = build_xml(
        0.008, 0.010, args.n_theta, args.n_r, args.n_z,
        args.young, args.poisson, args.damping, n_wall=args.n_wall,
    )
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(xml, encoding="utf-8")
    print(f"[scene] wrote {out}")

    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    print(f"[scene] nflex={model.nflex} nvert={model.nflexvert} nelem={model.nflexelem} nv={model.nv}")
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "top_slide")
    data.qpos[model.jnt_qposadr[jid]] = -args.press
    data.ctrl[0] = -args.press
    for _ in range(args.steps):
        mujoco.mj_step(model, data)
    print(f"[scene] steps={args.steps} ncon={data.ncon} qpos_top={data.qpos[model.jnt_qposadr[jid]]:.6g}")
    print(f"[scene] max|qvel|={np.max(np.abs(data.qvel)):.3g} finite={np.all(np.isfinite(data.qpos))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
