# -*- coding: utf-8 -*-
"""MuJoCo 圆柱约束压缩探针：mocap 上压头 + 接触力测量。

用于 P1 标定：给定 mesh 与 young/poisson/damping，压到指定 λ，输出
轴向力 F 与应力 S = -F/(A λ)（D2=B）。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def build_xml(young: float, poisson: float, damping: float, timestep: float = 1e-5) -> str:
    R, H, wall_t = 0.004, 0.010, 0.0005
    walls = []
    for j in range(16):
        th = 2 * np.pi * j / 16
        half_tan = R * np.tan(np.pi / 16) * 1.15
        x = (R + 0.0002 + wall_t / 2) * np.cos(th)
        y = (R + 0.0002 + wall_t / 2) * np.sin(th)
        walls.append(
            f'<geom type="box" size="{wall_t/2:.6g} {half_tan:.6g} {H/2:.6g}" '
            f'pos="{x:.6g} {y:.6g} {H/2:.6g}" euler="0 0 {np.degrees(th):.6g}" '
            'contype="1" conaffinity="1" friction="0.6 0.005 0.0001" '
            'solref="0.05 1" solimp="0.8 0.9 0.001"/>'
        )
    return f"""<mujoco model="tofu_compress_probe">
  <size memory="512M"/>
  <option timestep="{timestep}" gravity="0 0 0" integrator="discrete" cone="elliptic"/>
  <compiler angle="degree"/>
  <worldbody>
    <geom name="bottom" type="box" size="0.006 0.006 0.0005" pos="0 0 -0.0005"
          contype="1" conaffinity="1" friction="0.6 0.005 0.0001"
          solref="0.05 1" solimp="0.8 0.9 0.001"/>
    {''.join(walls)}
    <body name="top" mocap="true" pos="0 0 {H + 0.0005:.6g}">
      <geom name="top_platen" type="box" size="0.005 0.005 0.0005" mass="0.05"
            contype="1" conaffinity="1" friction="0.6 0.005 0.0001"
            solref="0.05 1" solimp="0.8 0.9 0.001"/>
    </body>
    <flexcomp name="tofu" type="gmsh" file="tofu_cyl.msh" dim="3"
              mass="0.05" radius="0.0001" pos="0 0 0">
      <elasticity young="{young:.6g}" poisson="{poisson:.6g}" damping="{damping:.6g}"/>
      <contact friction="0.6" contype="1" conaffinity="1"
               solref="0.05 1" solimp="0.8 0.9 0.001"/>
    </flexcomp>
  </worldbody>
</mujoco>"""


def contact_force_on_geom(model, data, gid: int) -> np.ndarray:
    total = np.zeros(3)
    for i in range(data.ncon):
        c = data.contact[i]
        if gid not in (c.geom1, c.geom2):
            continue
        f = np.zeros(6)
        import mujoco

        mujoco.mj_contactForce(model, data, i, f)
        R = c.frame.reshape(3, 3)
        fw = R.T @ f[:3]
        if c.geom1 == gid:
            total += fw
        else:
            total -= fw
    return total


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="assets/mujoco/tofu_compress_probe.xml")
    p.add_argument("--young", type=float, default=26000)
    p.add_argument("--poisson", type=float, default=0.45)
    p.add_argument("--damping", type=float, default=10)
    p.add_argument("--press", type=float, default=0.0002)
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--timestep", type=float, default=1e-5)
    args = p.parse_args()

    import mujoco
    from tofu_sim.sim.fem import SVKConfig, SVKFem

    xml = build_xml(args.young, args.poisson, args.damping, args.timestep)
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(xml, encoding="utf-8")
    model = mujoco.MjModel.from_xml_path(str(out))
    data = mujoco.MjData(model)
    mid = model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "top")]
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "top_platen")
    fem = SVKFem(model, SVKConfig(args.young, args.poisson, args.damping))
    base_z = float(model.body_pos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "top"), 2])

    for i in range(args.steps):
        frac = min(1.0, i / max(args.steps * 0.5, 1))
        data.mocap_pos[mid] = [0.0, 0.0, base_z - args.press * frac]
        fem.apply(model, data)
        mujoco.mj_step(model, data)
    f = contact_force_on_geom(model, data, gid)
    area = np.pi * (0.004) ** 2
    lam = 1.0 - args.press / 0.010
    s = abs(float(f[2])) / (area * lam) / 1000.0
    print(f"ncon={data.ncon} press={args.press*1e3:.3f}mm lam={lam:.4f}")
    print(f"F_top={f}  |Fz|={abs(f[2]):.5f} N  S={s:.4f} kPa")
    print(f"max|qacc|={np.max(np.abs(data.qacc)):.4g} max|qvel|={np.max(np.abs(data.qvel)):.4g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
