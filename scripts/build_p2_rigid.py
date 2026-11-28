# -*- coding: utf-8 -*-
"""P2 刚性平行夹爪基线（Hand-E 等效几何），用于与 Fin Ray 对比。"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build() -> str:
    def jaw(side: str, sign: int) -> str:
        x0 = sign * 0.026
        pad_x = -sign * 0.0040
        return f'''<body name="{side}_carriage" pos="{x0:.6g} 0 0">
      <inertial pos="0 0 0" mass="0.02" diaginertia="2e-6 2e-6 2e-6"/>
      <joint name="{side}_slide" type="slide" axis="1 0 0" range="-0.04 0.04" damping="5"/>
      <geom type="box" size="0.004 0.012 0.020" pos="0 0 -0.020" mass="0.02"
            contype="1" conaffinity="1" friction="0.8 0.01 0.001"/>
      <geom name="{side}_pad" type="box" size="0.0015 0.012 0.018" pos="{pad_x:.6g} 0 -0.020" mass="0.005"
            contype="1" conaffinity="1" friction="1.6 0.01 0.001"
            solref="0.0005 1" solimp="0.95 0.99 0.001"/>
    </body>'''

    return f'''<mujoco model="p2_rigid_gripper">
  <option timestep="2e-4" gravity="0 0 -9.81" integrator="implicitfast"/>
  <compiler angle="radian"/>
  <worldbody>
    <light directional="true" pos="0 0 1" dir="0 0 -1" diffuse="0.8 0.8 0.8"/>
    <geom name="table" type="box" size="0.12 0.12 0.005" pos="0 0 -0.005"
          contype="1" conaffinity="1" friction="1.0 0.01 0.001"/>
    <body name="object" pos="0 0 0.015">
      <freejoint name="obj_free"/>
      <geom name="obj_geom" type="cylinder" size="0.010 0.015" mass="0.02"
            contype="1" conaffinity="1" friction="1.2 0.01 0.001"
            solref="0.004 1" solimp="0.9 0.98 0.001"/>
    </body>
    <body name="gripper" pos="0 0 0.05">
      <inertial pos="0 0 0" mass="0.05" diaginertia="1e-4 1e-4 1e-4"/>
      <joint name="lift" type="slide" axis="0 0 1" range="-0.02 0.06" damping="20"/>
      {jaw('left', -1)}
      {jaw('right', +1)}
    </body>
  </worldbody>
  <actuator>
    <position name="left_close" joint="left_slide" kp="2500" kv="40" ctrlrange="-0.04 0.04"/>
    <position name="right_close" joint="right_slide" kp="2500" kv="40" ctrlrange="-0.04 0.04"/>
    <position name="lift_act" joint="lift" kp="2000" kv="50" ctrlrange="-0.02 0.06"/>
  </actuator>
</mujoco>'''


def main():
    out = ROOT / "assets/mujoco/p2_rigid_gripper.xml"
    out.write_text(build(), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    raise SystemExit(main())
