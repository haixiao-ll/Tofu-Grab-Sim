# -*- coding: utf-8 -*-
"""PhysTwin 风格粒子/弹簧豆腐 + 平行板夹爪（XPBD 接触/摩擦）。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load_mesh():
    import meshio
    m = meshio.read(ROOT / "assets/mujoco/tofu_block_coarse.msh")
    pts = np.asarray(m.points, dtype=float)
    tets = np.asarray([c.data for c in m.cells if c.type == "tetra"][0], dtype=int)
    edges = set()
    for t in tets:
        for a in range(4):
            for b in range(a + 1, 4):
                i, j = int(t[a]), int(t[b]); edges.add((min(i, j), max(i, j)))
    return pts, tets, np.asarray(sorted(edges), dtype=int)


def simulate(target=0.014, lift=0.035, steps=1800, substeps=8, iters=12, mu=1.2):
    pts, tets, edges = load_mesh()
    N = len(pts); mass = 0.05 / N
    x = pts.copy(); v = np.zeros_like(x)
    rest_len = np.linalg.norm(pts[edges[:, 0]] - pts[edges[:, 1]], axis=1)
    rest_vol = np.abs(np.linalg.det(np.stack([
        pts[tets[:, 1]] - pts[tets[:, 0]],
        pts[tets[:, 2]] - pts[tets[:, 0]],
        pts[tets[:, 3]] - pts[tets[:, 0]]], axis=2))) / 6.0
    dt = 1e-3 / substeps
    table = 0.0
    frames = []; records = []
    for step in range(steps):
        ph = step / steps
        gap = 0.030 - (0.030 - target) * min(1.0, ph / 0.25)
        lf = lift * max(0.0, (ph - 0.55) / 0.45)
        for _ in range(substeps):
            v[:, 2] -= 9.81 * dt
            xp = x + v * dt
            for _ in range(iters):
                # distance constraints
                for k, (i, j) in enumerate(edges):
                    d = xp[j] - xp[i]; L = np.linalg.norm(d)
                    if L < 1e-9: continue
                    corr = (L - rest_len[k]) / L * d
                    xp[i] += 0.5 * corr; xp[j] -= 0.5 * corr
                # tet volume constraints
                for k, t in enumerate(tets):
                    a, b, c, d = t
                    vol = np.dot(xp[b] - xp[a], np.cross(xp[c] - xp[a], xp[d] - xp[a])) / 6.0
                    dv = (vol - rest_vol[k]) / max(abs(rest_vol[k]), 1e-12)
                    # cheap gradient: move along vertex normals
                    if abs(dv) > 1e-6:
                        n = np.cross(xp[c] - xp[a], xp[d] - xp[a])
                        grad = np.array([-n, n, np.cross(xp[d] - xp[a], xp[b] - xp[a]), -np.cross(xp[c] - xp[a], xp[b] - xp[a])]) / 6.0
                        denom = np.sum(grad * grad) + 1e-12
                        lam = -vol / denom * 0.3
                        xp[t] += lam * grad
                # table
                low = xp[:, 2] < table
                xp[low, 2] = table
                # flat pads
                for side, plane in ((-1, -gap / 2), (1, gap / 2)):
                    ids = np.where((xp[:, 2] > -0.001) & (xp[:, 2] < 0.021))[0]
                    pen = (plane - xp[ids, 0]) * side
                    hit = pen > 0
                    ids = ids[hit]; pen = pen[hit]
                    if len(ids):
                        xp[ids, 0] = plane
                        # friction: drag vertical toward pad lift
                        target_z = pts[ids, 2] + lf
                        dz = target_z - xp[ids, 2]
                        dz = np.clip(dz, -mu * pen, mu * pen)
                        xp[ids, 2] += dz
            v = (xp - x) / dt
            x = xp
        if step % 20 == 0:
            frames.append(x.copy())
            records.append((step, float(x[:, 2].min()), float(x[:, 2].max()), float(np.abs(x[:, 0] - pts[:, 0]).max())))
        if not np.all(np.isfinite(x)):
            print("NaN", step); break
    out = ROOT / "artifacts/p2/phys"
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "xpbd.npz", rest=pts, x=x, frames=np.asarray(frames), tets=tets, records=np.asarray(records))
    print("final", x[:, 2].min(), x[:, 2].max(), "success", x[:, 2].min() > 0.008)


if __name__ == "__main__":
    simulate()
