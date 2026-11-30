# -*- coding: utf-8 -*-
"""XPBD 弹簧-质点豆腐 + 两侧控制点拖拽（PhysTwin-lite）。"""

from __future__ import annotations

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    import meshio
    m = meshio.read(ROOT / "assets/mujoco/tofu_block_coarse.msh")
    pts = np.asarray(m.points, dtype=float); n = len(pts)
    edges = []
    for i in range(n):
        for j in range(i + 1, n):
            if np.linalg.norm(pts[j] - pts[i]) < 0.011:
                edges.append((i, j))
    edges = np.asarray(edges, dtype=int)
    rest = np.linalg.norm(pts[edges[:, 0]] - pts[edges[:, 1]], axis=1)
    ctrl0 = np.array([[sx, y, z] for sx in (-0.015, 0.015) for z in (0.004, 0.010, 0.016) for y in (-0.006, 0.0, 0.006)])
    # 面积接触：把每个控制点负责的侧面节点都连上（不是每点只连 3 个）
    cedges = []
    for side in (-1, 1):
        pidx = np.where((np.sign(pts[:,0]) == side) & (np.abs(pts[:,0]) > 0.012) &
                        (pts[:,2] > 0.001) & (pts[:,2] < 0.019) &
                        (np.abs(pts[:,1]) < 0.008))[0]
        for j in pidx:
            cand = np.where(np.sign(ctrl0[:,0]) == side)[0]
            ci = cand[np.argmin(np.linalg.norm(ctrl0[cand] - pts[j], axis=1))]
            cedges.append((int(ci), int(j)))
    cedges = np.asarray(cedges)
    crest = np.linalg.norm(ctrl0[cedges[:, 0]] - pts[cedges[:, 1]], axis=1)
    x = pts.copy(); v = np.zeros_like(x)
    dt = 1e-3; steps = 1600; iters = 15; frames = []; rec = []
    for step in range(steps):
        lift = 0.035 * max(0.0, (step / steps - 0.30) / 0.70)
        squeeze = 0.0040 * min(1.0, step / 300.0)
        ctrl = ctrl0.copy()
        ctrl[:, 0] -= np.sign(ctrl[:, 0]) * squeeze
        ctrl[:, 2] += lift
        v[:, 2] -= 9.81 * dt
        xp = x + v * dt
        for _ in range(iters):
            for k, (i, j) in enumerate(edges):
                d = xp[j] - xp[i]; L = np.linalg.norm(d)
                if L < 1e-9: continue
                corr = (L - rest[k]) / L * d * 0.5
                xp[i] += corr; xp[j] -= corr
            for k, (ci, j) in enumerate(cedges):
                d = xp[j] - ctrl[ci]; L = np.linalg.norm(d)
                if L < 1e-9: continue
                corr = (L - crest[k]) / L * d * 0.5
                xp[j] -= corr
            low = xp[:, 2] < 0; xp[low, 2] = 0
        v = (xp - x) / dt
        x = xp
        if step % 20 == 0:
            frames.append(x.copy())
            rec.append((step, float(x[:, 2].min()), float(x[:, 2].max())))
        if not np.all(np.isfinite(x)):
            print("NaN", step); break
    out = ROOT / "artifacts/p2/phys"; out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "control_xpbd.npz", rest=pts, x=x, frames=np.asarray(frames), ctrl=ctrl, records=np.asarray(rec))
    print("final", x[:, 2].min(), x[:, 2].max())


if __name__ == "__main__":
    main()
