# -*- coding: utf-8 -*-
"""圆柱试样的结构化四面体网格（用于 MuJoCo flexcomp direct）。

尺寸对应论文：φ8 mm × 10 mm。
网格：轴向 n_z 层、径向 n_r 环、周向 n_theta 段；中心轴单独一个点。
"""

from __future__ import annotations

import numpy as np


def make_cylinder_tet(
    diameter_m: float = 0.008,
    height_m: float = 0.010,
    n_theta: int = 12,
    n_r: int = 2,
    n_z: int = 6,
) -> tuple[np.ndarray, np.ndarray]:
    """返回 (vertices[N,3], tets[M,4])，底面 z=0，顶面 z=height。"""
    if n_theta < 6 or n_r < 1 or n_z < 2:
        raise ValueError("n_theta>=6, n_r>=1, n_z>=2")
    R = diameter_m / 2.0
    radii = np.linspace(R / n_r, R, n_r)
    thetas = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False)

    verts: list[list[float]] = []
    layer_index: list[dict] = []
    for k in range(n_z):
        z = height_m * k / (n_z - 1)
        idx = {"center": len(verts)}
        verts.append([0.0, 0.0, z])
        for i, r in enumerate(radii):
            ring = []
            for j, th in enumerate(thetas):
                ring.append(len(verts))
                verts.append([r * np.cos(th), r * np.sin(th), z])
            idx[i] = ring
        layer_index.append(idx)

    tris: list[tuple[int, int, int]] = []
    # 中心 -> 第一环
    c = layer_index[0]["center"]
    for j in range(n_theta):
        jn = (j + 1) % n_theta
        tris.append((c, layer_index[0][0][j], layer_index[0][0][jn]))
    # 环 i -> 环 i+1
    for i in range(n_r - 1):
        for j in range(n_theta):
            jn = (j + 1) % n_theta
            a = layer_index[0][i][j]
            b = layer_index[0][i][jn]
            c2 = layer_index[0][i + 1][jn]
            d = layer_index[0][i + 1][j]
            tris.append((a, b, c2))
            tris.append((a, c2, d))

    tets: list[tuple[int, int, int, int]] = []
    for k in range(n_z - 1):
        lo, hi = layer_index[k], layer_index[k + 1]
        for tri in tris:
            # tri 是第 0 层的索引模式；用相对位置映射到 lo/hi
            a0, b0, c0 = tri
            # 从第 0 层索引反推 (ring, theta) 并映射到当前层
            def remap(idx0: int, layer: dict) -> int:
                if idx0 == layer_index[0]["center"]:
                    return layer["center"]
                for i in range(n_r):
                    ring0 = layer_index[0][i]
                    if idx0 in ring0:
                        return layer[i][ring0.index(idx0)]
                raise KeyError(idx0)

            a, b, c3 = remap(a0, lo), remap(b0, lo), remap(c0, lo)
            A, B, C = remap(a0, hi), remap(b0, hi), remap(c0, hi)
            for tet in ((a, b, c3, A), (b, c3, A, B), (c3, A, B, C)):
                p = np.asarray([verts[t] for t in tet])
                vol = np.linalg.det(
                    np.stack([p[1] - p[0], p[2] - p[0], p[3] - p[0]], axis=1)
                ) / 6.0
                if vol < 0:
                    tet = (tet[0], tet[1], tet[3], tet[2])
                tets.append(tet)

    return np.asarray(verts, dtype=float), np.asarray(tets, dtype=int)
