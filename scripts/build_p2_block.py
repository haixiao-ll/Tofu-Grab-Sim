# -*- coding: utf-8 -*-
"""把 P2 抓取场景的圆柱替换为 30×30×20 mm 方块（刚体几何，后续换豆腐软体）。"""

from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]


def main():
    for src, dst in [
        ("p2_finray_gripper.xml", "p2_finray_block.xml"),
        ("p2_rigid_gripper.xml", "p2_rigid_block.xml"),
    ]:
        s = (ROOT / "assets/mujoco" / src).read_text(encoding="utf-8")
        new = '''<body name="object" pos="0 0 0.010">
      <freejoint name="obj_free"/>
      <geom name="obj_geom" type="box" size="0.015 0.015 0.010" mass="0.02"
            contype="1" conaffinity="1" friction="1.2 0.01 0.001"
            solref="0.004 1" solimp="0.9 0.98 0.001"/>
    </body>'''
        s2, n = re.subn(r'<body name="object".*?</body>', new, s, flags=re.S)
        if n != 1:
            raise SystemExit(f"object block not found in {src}")
        s = s2
        (ROOT / "assets/mujoco" / dst).write_text(s, encoding="utf-8")
        print("wrote", dst)


if __name__ == "__main__":
    raise SystemExit(main())
