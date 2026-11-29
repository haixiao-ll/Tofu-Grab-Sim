# -*- coding: utf-8 -*-
"""PhysTwin 风格豆腐：弹簧-质点 + 两侧控制点拖拽（不依赖夹爪碰撞）。"""

from __future__ import annotations

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load_mesh():
    import meshio
    m = meshio.read(ROOT / "assets/mujoco/tofu_block_coarse.msh")
    pts = np.asarray(m.points, dtype=float)
    return pts


def build_springs(pts, radius=0.011):
    n = len(pts); edges = []
    for i in range(n):
        d = np.linalg.norm(pts[i + 1:] - pts[i], axis=1)
        js = np.where(d < radius)[0] + i + 1
        for j in js:
            edges.append((i, int(j)))
    e = np.asarray(edges, dtype=int)
    return e, np.linalg.norm(pts[e[:, 0]] - pts[e[:, 1]], axis=1)


def main():
    pts = load_mesh(); n = len(pts)
    edges, rest = build_springs(pts)
    mass = 0.05 / n
    x = pts.copy(); v = np.zeros_like(x)
    # 两侧控制点：各 3x3 点，贴在豆腐侧面
    ctrl0 = []
    for sx in (-0.015, 0.015):
        for z in (0.004, 0.010, 0.016):
            for y in (-0.006, 0.0, 0.006):
                ctrl0.append([sx, y, z])
    ctrl0 = np.asarray(ctrl0)
    # 每个控制点连接最近的 3 个豆腐点
    cedges = []
    for ci, c in enumerate(ctrl0):
        d = np.linalg.norm(pts - c, axis=1)
        for j in np.argsort(d)[:3]:
            cedges.append((ci, int(j)))
    cedges = np.asarray(cedges)
    ctrl = ctrl0.copy()
    dt = 2e-4; k = 1200.0; kc = 5000.0; damp = 2.0
    frames = []; records = []
    steps = 2400
    for step in range(steps):
        ph = step / steps
        # 先贴近，再保持，再提升
        lift = 0.035 * max(0.0, (ph - 0.35) / 0.65)
        ctrl = ctrl0 + np.array([0.0, 0.0, lift])
        f = np.tile(mass * np.array([0.0, 0.0, -9.81]), (n, 1))
        # 豆腐弹簧
        d = x[edges[:, 1]] - x[edges[:, 0]]
        L = np.linalg.norm(d, axis=1); u = d / np.maximum(L, 1e-9)[:, None]
        fs = k * (L - rest)[:, None] * u
        np.add.at(f, edges[:, 0], fs); np.add.at(f, edges[:, 1], -fs)
        # 控制点弹簧
        dc = x[cedges[:, 1]] - ctrl[cedges[:, 0]]
        Lc = np.linalg.norm(dc, axis=1); uc = dc / np.maximum(Lc, 1e-9)[:, None]
        fc = kc * (Lc - np.linalg.norm(ctrl0[cedges[:, 0]] - pts[cedges[:, 1]], axis=1))[:, None] * uc
        np.add.at(f, cedges[:, 1], fc)
        v += dt * f / mass
        v *= np.exp(-damp * dt)
        x += dt * v
        low = x[:, 2] < 0; x[low, 2] = 0; v[low, 2] = 0
        if step % 20 == 0:
            frames.append(x.copy())
            records.append((step, float(x[:, 2].min()), float(x[:, 2].max())))
        if not np.all(np.isfinite(x)):
            print("NaN", step); break
    out = ROOT / "artifacts/p2/phys"; out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "control_pull.npz", rest=pts, x=x, frames=np.asarray(frames), ctrl=ctrl, records=np.asarray(records))
    print("final", x[:, 2].min(), x[:, 2].max())


if __name__ == "__main__":
    main()
