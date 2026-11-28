# -*- coding: utf-8 -*-
"""iCANN-FEM × MuJoCo 约束压缩探针。

- MuJoCo 提供 gmsh tet 网格、约束腔、mocap 压头、接触；
- 每个 tet 的 iCANN 本构由 `ICANNFem` 计算，写入 qfrc_applied。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _bottom_ids(msh_path: Path) -> list[int]:
    """读取 2.2 ASCII msh，返回 z≈0 的 0-based 节点下标。"""
    ids: list[int] = []
    with msh_path.open("r", encoding="ascii") as f:
        lines = f.read().splitlines()
    i = lines.index("$Nodes") + 1
    n = int(lines[i]); i += 1
    for k in range(n):
        parts = lines[i + k].split()
        z = float(parts[3])
        if abs(z) < 1e-9:
            ids.append(k)
    return ids


def build_xml(timestep: float = 2e-5) -> str:
    R, H, wall_t = 0.004, 0.010, 0.0005
    msh = ROOT / "assets/mujoco/tofu_cyl.msh"
    pins = " ".join(str(x) for x in _bottom_ids(msh))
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
            'solref="0.0001 1" solimp="0.99 0.999 0.0001"/>'
        )
    return f"""<mujoco model="tofu_icann_fem">
  <size memory="512M"/>
  <option timestep="{timestep}" gravity="0 0 0" integrator="Euler" cone="elliptic"/>
  <compiler angle="degree"/>
  <worldbody>
    <geom name="bottom" type="box" size="0.006 0.006 0.0005" pos="0 0 -0.0005"
          contype="1" conaffinity="1" friction="0.6 0.005 0.0001"
          solref="0.0001 1" solimp="0.99 0.999 0.0001"/>
    {''.join(walls)}
    <body name="top" mocap="true" pos="0 0 {H + 0.0005:.6g}">
      <geom name="top_platen" type="box" size="0.005 0.005 0.0005" mass="0.05"
            contype="1" conaffinity="1" friction="0.6 0.005 0.0001"
            solref="0.0001 1" solimp="0.99 0.999 0.0001"/>
    </body>
    <flexcomp name="tofu" type="gmsh" file="tofu_cyl.msh" dim="3"
              mass="0.05" radius="0.0001" pos="0 0 0">
      <contact friction="0.6" contype="1" conaffinity="1"
               solref="0.0001 1" solimp="0.99 0.999 0.0001"/>
      <pin id="{pins}"/>
    </flexcomp>
  </worldbody>
</mujoco>"""


def contact_force_on_geom(model, data, gid: int) -> np.ndarray:
    import mujoco

    total = np.zeros(3)
    for i in range(data.ncon):
        c = data.contact[i]
        if gid not in (c.geom1, c.geom2):
            continue
        f = np.zeros(6)
        mujoco.mj_contactForce(model, data, i, f)
        R = c.frame.reshape(3, 3)
        fw = R.T @ f[:3]
        total += fw if c.geom1 == gid else -fw
    return total


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--tofu", choices=["silken", "firm", "extrafirm"], default="silken")
    p.add_argument("--out", default="assets/mujoco/tofu_icann_fem.xml")
    p.add_argument("--press", type=float, default=0.0002)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--timestep", type=float, default=2e-5)
    args = p.parse_args()

    import mujoco
    from tofu_sim.sim.icann_fem import ICANNFem

    xml = build_xml(args.timestep)
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(xml, encoding="utf-8")
    model = mujoco.MjModel.from_xml_path(str(out))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    fem = ICANNFem(args.tofu)
    fem.bind_model(model, data)
    mid = model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "top")]
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "top_platen")
    base_z = float(model.body_pos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "top"), 2])

    for i in range(args.steps):
        frac = min(1.0, i / max(args.steps * 0.5, 1))
        data.mocap_pos[mid] = [0.0, 0.0, base_z - args.press * frac]
        fem.apply(data)
        mujoco.mj_step(model, data)

    f = contact_force_on_geom(model, data, gid)
    area = np.pi * 0.004**2
    lam = 1.0 - args.press / 0.010
    s = abs(float(f[2])) / (area * lam) / 1000.0
    print(f"tofu={args.tofu} ncon={data.ncon} press={args.press*1e3:.3f}mm lam={lam:.4f}")
    print(f"F_top={f}  |Fz|={abs(f[2]):.5f} N  S={s:.4f} kPa")
    print(f"max|qacc|={np.max(np.abs(data.qacc)):.4g} max|qvel|={np.max(np.abs(data.qvel)):.4g}")
    cmean = np.mean([np.diag(c) for c in np.asarray(fem.state.C_prev)], axis=0)
    print(f"C mean diag={cmean}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
