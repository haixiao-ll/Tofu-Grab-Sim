# -*- coding: utf-8 -*-
"""P2 简化 Fin Ray 夹爪场景生成 + 刚体圆柱闭合/提升冒烟。"""

from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build_xml(object_radius=0.010, object_height=0.030, soft=True) -> str:
    # 3 段等效 Fin Ray 指；铰链 + 扭转弹簧近似 CBCM
    def finger(side: str, sign: int) -> str:
        x0 = sign * 0.028
        pad_x = -sign * 0.0032
        s = f'''<body name="{side}_carriage" pos="{x0:.6g} 0 0">
      <inertial pos="0 0 0" mass="0.01" diaginertia="1e-6 1e-6 1e-6"/>
      <joint name="{side}_slide" type="slide" axis="1 0 0" range="-0.04 0.04" damping="5"/>
      <body name="{side}_l0" pos="0 0 0">
        <joint name="{side}_j0" type="hinge" axis="0 1 0" stiffness="0.020" damping="0.002" range="-1.4 1.4"/>
        <geom type="box" size="0.003 0.010 0.008" pos="0 0 -0.008" mass="0.004"
              contype="1" conaffinity="1" friction="0.8 0.01 0.001"/>
        <geom type="box" size="0.0012 0.010 0.008" pos="{pad_x:.6g} 0 -0.008" mass="0.001"
              contype="1" conaffinity="1" friction="2.0 0.01 0.001"
              solref="0.0005 1" solimp="0.95 0.99 0.001"/>
        <body name="{side}_l1" pos="0 0 -0.016">
          <joint name="{side}_j1" type="hinge" axis="0 1 0" stiffness="0.012" damping="0.001" range="-1.6 1.6"/>
          <geom type="box" size="0.003 0.010 0.008" pos="0 0 -0.008" mass="0.003"
                contype="1" conaffinity="1" friction="0.8 0.01 0.001"/>
          <geom type="box" size="0.0012 0.010 0.008" pos="{pad_x:.6g} 0 -0.008" mass="0.001"
                contype="1" conaffinity="1" friction="2.0 0.01 0.001"
                solref="0.0005 1" solimp="0.95 0.99 0.001"/>
          <body name="{side}_l2" pos="0 0 -0.016">
            <joint name="{side}_j2" type="hinge" axis="0 1 0" stiffness="0.008" damping="0.001" range="-1.8 1.8"/>
            <geom type="box" size="0.003 0.010 0.008" pos="0 0 -0.008" mass="0.002"
                  contype="1" conaffinity="1" friction="0.8 0.01 0.001"/>
            <geom type="box" size="0.0012 0.010 0.008" pos="{pad_x:.6g} 0 -0.008" mass="0.001"
                  contype="1" conaffinity="1" friction="2.0 0.01 0.001"
                  solref="0.0005 1" solimp="0.95 0.99 0.001"/>
          </body>
        </body>
      </body>
    </body>'''
        return s

    return f'''<mujoco model="p2_finray_gripper">
  <option timestep="2e-4" gravity="0 0 -9.81" integrator="implicitfast"/>
  <compiler angle="radian" discardvisual="false"/>
  <visual><global offwidth="1280" offheight="960"/></visual>
  <worldbody>
    <light directional="true" pos="0 0 1" dir="0 0 -1" diffuse="0.8 0.8 0.8"/>
    <geom name="table" type="box" size="0.12 0.12 0.005" pos="0 0 -0.005"
          contype="1" conaffinity="1" friction="1.0 0.01 0.001"/>
    <body name="object" pos="0 0 {object_height/2:.6g}">
      <freejoint name="obj_free"/>
      <geom name="obj_geom" type="cylinder" size="{object_radius:.6g} {object_height/2:.6g}"
            mass="0.02" contype="1" conaffinity="1" friction="1.2 0.01 0.001"
            solref="0.004 1" solimp="0.9 0.98 0.001"/>
    </body>
    <body name="gripper" pos="0 0 0.05">
      <inertial pos="0 0 0" mass="0.05" diaginertia="1e-4 1e-4 1e-4"/>
      <joint name="lift" type="slide" axis="0 0 1" range="-0.02 0.06" damping="20"/>
      {finger('left', -1)}
      {finger('right', +1)}
    </body>
  </worldbody>
  <actuator>
    <position name="left_close" joint="left_slide" kp="2500" kv="40" ctrlrange="-0.04 0.04"/>
    <position name="right_close" joint="right_slide" kp="2500" kv="40" ctrlrange="-0.04 0.04"/>
    <position name="lift_act" joint="lift" kp="2000" kv="50" ctrlrange="-0.02 0.06"/>
  </actuator>
</mujoco>'''


def main():
    import mujoco
    import numpy as np

    p = argparse.ArgumentParser()
    p.add_argument("--out", default="assets/mujoco/p2_finray_gripper.xml")
    p.add_argument("--steps", type=int, default=3000)
    args = p.parse_args()
    out = ROOT / args.out
    out.write_text(build_xml(), encoding="utf-8")
    m = mujoco.MjModel.from_xml_path(str(out))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    obj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "object")
    print("nq", m.nq, "nv", m.nv, "nu", m.nu, "obj z", d.xpos[obj, 2])
    for i in range(args.steps):
        frac = min(1.0, i / (args.steps * 0.4))
        # 闭合到 ±16 mm；最后 30% 提升
        close = 0.020 * min(1.0, frac / 0.7)
        d.ctrl[0] = close
        d.ctrl[1] = -close
        d.ctrl[2] = 0.035 * max(0.0, (frac - 0.7) / 0.3)
        mujoco.mj_step(m, d)
    print("object z", d.xpos[obj, 2], "slip", d.xpos[obj, 2] - 0.015)
    print("ncon", d.ncon, "qpos close", d.qpos[:2])


if __name__ == "__main__":
    raise SystemExit(main())
