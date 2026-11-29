# -*- coding: utf-8 -*-
"""2D Fin Ray 指骨梁模型：XPBD 距离/弯曲 + 豆腐侧平面接触。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "web/p2_3dgs"


def build_right():
    # front 0-3, back 4-7
    rest = np.array([
        [0.0245, 0.050], [0.0250, 0.034], [0.0258, 0.018], [0.0265, 0.002],
        [0.0495, 0.050], [0.0435, 0.034], [0.0365, 0.018], [0.0285, 0.002],
    ])
    edges = []
    for chain in ([0, 1], [1, 2], [2, 3], [4, 5], [5, 6], [6, 7]):
        edges.append((chain[0], chain[1]))
    edges += [(1, 5), (2, 6), (3, 7), (0, 4)]
    bends = [(0, 2), (1, 3), (4, 6), (5, 7)]
    return rest, edges, bends


def solve(rest, edges, bends, base_x, base_z, plane, iters=120):
    p = rest.copy()
    p[0] = (base_x, base_z)
    p[4] = (base_x + 0.025, base_z)
    fixed = {0, 4}
    Ls = [np.linalg.norm(rest[j] - rest[i]) for i, j in edges]
    Lb = [np.linalg.norm(rest[j] - rest[i]) for i, j in bends]
    for _ in range(iters):
        for (i, j), L in zip(edges, Ls):
            d = p[j] - p[i]; n = np.linalg.norm(d)
            if n < 1e-9: continue
            corr = (n - L) / n * d
            wi, wj = (0.0 if i in fixed else 1.0), (0.0 if j in fixed else 1.0)
            s = wi + wj
            if s == 0: continue
            p[i] += corr * wi / s
            p[j] -= corr * wj / s
        for (i, j), L in zip(bends, Lb):
            if i in fixed or j in fixed: continue
            d = p[j] - p[i]; n = np.linalg.norm(d)
            if n < 1e-9: continue
            corr = (n - L) / n * d
            p[i] += corr * 0.25
            p[j] -= corr * 0.25
    # final contact projection: 接触约束最后生效，不能被梁约束拉回
    for idx in (1, 2, 3):
        if 0.0 <= p[idx, 1] <= 0.021 and p[idx, 0] < plane:
            p[idx, 0] += 0.25 * (plane - p[idx, 0])
    return p


def main():
    z = np.load(ROOT / "artifacts/p2/gnn/grasp_high_silken.npz")
    frames = z["frames"]
    idx = np.linspace(0, len(frames) - 1, 30).astype(int)
    rest, edges, bends = build_right()
    out = []
    for k, fi in enumerate(idx):
        x = frames[fi]
        tofu_half = float(np.max(np.abs(x[:, 0])))
        ph = k / 29.0
        approach = 0.045 * max(0.0, 1.0 - ph * 29.0 / 7.0)
        # 闭合：基座向内移动，直到 front pad 目标面贴住豆腐
        close = 0.0200 * min(1.0, (k / 7.0))
        base_x = 0.0245 - close
        base_z = 0.050 + approach
        plane = tofu_half + 0.0015
        # 未接触时保持刚性，只有 front beam 碰到豆腐才允许弯曲
        rigid = rest.copy()
        rigid[:, 0] -= close
        rigid[:, 1] += approach
        front_contact = any(0.0 <= rigid[i, 1] <= 0.021 and rigid[i, 0] < plane for i in (1, 2, 3))
        p = solve(rest, edges, bends, base_x, base_z, plane) if front_contact else rigid
        q = p.copy(); q[:, 0] *= -1.0
        out.append({"right": p.round(6).tolist(), "left": q.round(6).tolist()})
    (OUT / "fingers.json").write_text(json.dumps({"frames": out}), encoding="utf-8")
    print("saved", len(out), "frames")


if __name__ == "__main__":
    main()
