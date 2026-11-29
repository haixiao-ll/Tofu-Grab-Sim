# -*- coding: utf-8 -*-
"""PhysTwin-lite：Warp 弹簧-质点豆腐 + 两侧控制点拖拽。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import warp as wp

ROOT = Path(__file__).resolve().parents[1]
wp.init()
wp.set_device("cuda:0")


@wp.kernel
def spring_force(
    x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    cx: wp.array(dtype=wp.vec3),
    cv: wp.array(dtype=wp.vec3),
    n_obj: int,
    springs: wp.array(dtype=wp.vec2i),
    rest: wp.array(dtype=float),
    Y: float,
    dash: float,
    f: wp.array(dtype=wp.vec3),
):
    i = wp.tid()
    a = springs[i][0]
    b = springs[i][1]
    xa = x[a]
    va = v[a]
    xb = x[b]
    vb = v[b]
    if a >= n_obj:
        xa = cx[a - n_obj]
        va = cv[a - n_obj]
    if b >= n_obj:
        xb = cx[b - n_obj]
        vb = cv[b - n_obj]
    d = xb - xa
    dist = wp.length(d)
    if dist < 1e-6:
        return
    n = d / dist
    fs = Y * (dist / rest[i] - 1.0) * n
    fv = dash * wp.dot(vb - va, n) * n
    F = fs + fv
    if a < n_obj:
        wp.atomic_add(f, a, F)
    if b < n_obj:
        wp.atomic_sub(f, b, F)


@wp.kernel
def integrate(
    x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    f: wp.array(dtype=wp.vec3),
    m: float,
    dt: float,
    damp: float,
):
    i = wp.tid()
    vv = v[i] + (f[i] / m + wp.vec3(0.0, 0.0, -9.81)) * dt
    vv = vv * wp.exp(-damp * dt)
    xx = x[i] + vv * dt
    if xx[2] < 0.0:
        xx = wp.vec3(xx[0], xx[1], 0.0)
        vv = wp.vec3(vv[0], vv[1], 0.0)
    x[i] = xx
    v[i] = vv


def main():
    import meshio
    m = meshio.read(ROOT / "assets/mujoco/tofu_block_coarse.msh")
    pts = np.asarray(m.points, dtype=np.float32); n = len(pts)
    # 控制点：两侧各 3x3
    ctrl = np.array([[sx, y, z] for sx in (-0.015, 0.015) for z in (0.004, 0.010, 0.016)
                     for y in (-0.006, 0.0, 0.006)], dtype=np.float32)
    springs = []
    for i in range(n):
        for j in range(i + 1, n):
            if np.linalg.norm(pts[j] - pts[i]) < 0.011:
                springs.append((i, j))
    for ci in range(len(ctrl)):
        for j in np.argsort(np.linalg.norm(pts - ctrl[ci], axis=1))[:3]:
            springs.append((n + ci, int(j)))
    sp = np.asarray(springs, dtype=np.int32)
    def pos(idx):
        return np.where(idx[:, None] < n, pts[np.minimum(idx, n - 1)], ctrl[np.maximum(idx - n, 0)])
    rest = np.linalg.norm(pos(sp[:, 0]) - pos(sp[:, 1]), axis=1)
    rest = rest.astype(np.float32)

    dev = "cuda:0"
    x = wp.array(pts, dtype=wp.vec3, device=dev)
    v = wp.zeros(n, dtype=wp.vec3, device=dev)
    f = wp.zeros(n, dtype=wp.vec3, device=dev)
    wps = wp.array(sp, dtype=wp.vec2i, device=dev)
    wpr = wp.array(rest, dtype=float, device=dev)
    cx = wp.array(ctrl, dtype=wp.vec3, device=dev)
    cv = wp.zeros(len(ctrl), dtype=wp.vec3, device=dev)
    frames = []; records = []
    dt = 1.0 / 2000.0; steps = 2400; Y = 120.0
    for step in range(steps):
        ph = step / steps
        lift = 0.035 * max(0.0, (ph - 0.30) / 0.70)
        c = ctrl.copy(); c[:, 2] += lift
        wp.copy(cx, wp.array(c, dtype=wp.vec3, device=dev))
        f.zero_()
        wp.launch(spring_force, dim=len(sp), inputs=[x, v, cx, cv, n, wps, wpr, Y, 2.0], outputs=[f])
        wp.launch(integrate, dim=n, inputs=[x, v, f, 0.05 / n, dt, 3.0])
        if step % 20 == 0:
            arr = x.numpy()
            frames.append(arr.copy())
            records.append((step, float(arr[:, 2].min()), float(arr[:, 2].max())))
    out = ROOT / "artifacts/p2/phys"; out.mkdir(parents=True, exist_ok=True)
    arr = x.numpy()
    np.savez(out / "phystwin_tofu.npz", rest=pts, x=arr, frames=np.asarray(frames), records=np.asarray(records), ctrl=ctrl)
    print("final", arr[:, 2].min(), arr[:, 2].max())


if __name__ == "__main__":
    main()
