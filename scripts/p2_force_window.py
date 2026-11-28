# -*- coding: utf-8 -*-
"""P2 夹爪力窗口：Fin Ray 三指/刚性基线，刚性圆柱闭合→提升。"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tofu_sim.sim.run_log import RunLogger  # noqa: E402


def simulate(xml: Path, close: float, steps: int = 6000):
    import mujoco

    m = mujoco.MjModel.from_xml_path(str(xml))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    obj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "object")
    z0 = float(d.xpos[obj, 2])
    max_n = 0.0
    for i in range(steps):
        frac = min(1.0, i / (steps * 0.35))
        c = close * min(1.0, frac / 0.7)
        d.ctrl[0] = c
        d.ctrl[1] = -c
        d.ctrl[2] = 0.035 * max(0.0, (frac - 0.7) / 0.3)
        mujoco.mj_step(m, d)
        for k in range(d.ncon):
            con = d.contact[k]
            if obj in (con.geom1, con.geom2):
                f = np.zeros(6)
                mujoco.mj_contactForce(m, d, k, f)
                max_n = max(max_n, abs(float(f[0])))
    z = float(d.xpos[obj, 2])
    return {
        "close": close,
        "z0": z0,
        "z": z,
        "slip": z - z0,
        "success": bool(z > 0.03),
        "max_normal": max_n,
        "ncon": int(d.ncon),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--xml", default="assets/mujoco/p2_finray_gripper.xml")
    p.add_argument("--targets", nargs="+", type=float,
                   default=[0.010, 0.012, 0.014, 0.016, 0.018, 0.020, 0.022])
    p.add_argument("--out", default="artifacts/p2")
    a = p.parse_args()
    log = RunLogger(a.out + "/logs", "p2_force_window")
    rows = []
    for c in a.targets:
        r = simulate(ROOT / a.xml, c)
        rows.append(r)
        log.event("trial", **r)
        print(r)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    with (out / "force_window.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    log.close()


if __name__ == "__main__":
    raise SystemExit(main())
