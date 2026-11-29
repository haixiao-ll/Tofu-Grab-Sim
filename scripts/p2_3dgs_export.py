# -*- coding: utf-8 -*-
"""导出 iCANN-GNN 抓取轨迹为 Web 3DGS 帧数据。"""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "web/p2_3dgs"


def boundary_faces(tets, pts):
    d = {}
    for t in tets:
        c = t.mean(axis=0)
        for a, b, cc in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)):
            i, j, k = int(t[a]), int(t[b]), int(t[cc])
            p0, p1, p2 = pts[i], pts[j], pts[k]
            n = np.cross(p1 - p0, p2 - p0)
            if np.dot(n, (p0 + p1 + p2) / 3 - c) < 0:
                j, k = k, j
            key = tuple(sorted((i, j, k)))
            d.setdefault(key, (i, j, k))
    return np.asarray(list(d.values()), dtype=np.int64)


def export(npz, lift, name, tofu="firm"):
    base = {"silken": (0.98, 0.94, 0.82), "firm": (0.94, 0.85, 0.68), "extrafirm": (0.88, 0.76, 0.55)}[tofu]
    z = np.load(npz)
    frames = z["frames"]; rest = z["rest"]; tets = z["tets"]
    tri = boundary_faces(tets, rest)
    cent = rest[tri].mean(1)
    base_pts = np.vstack([rest, cent])
    base_n = len(rest)
    out = []
    sel = np.linspace(0, len(frames) - 1, 30).astype(int)
    for fi in sel:
        x = frames[fi]
        pts = np.vstack([x, x[tri].mean(1)])
        u = pts - (base_pts + np.array([0.0, 0.0, lift]))
        sq = np.abs(u[:, 0]) / 0.005
        # cream tofu -> orange contact
        col = np.zeros((len(pts), 3))
        col[:, 0] = base[0] - 0.12 * sq
        col[:, 1] = base[1] - 0.35 * sq
        col[:, 2] = base[2] - 0.45 * sq
        col = np.clip(col, 0.08, 1.0)
        out.append({"points": pts.astype(np.float32).round(6).tolist(),
                    "colors": col.astype(np.float32).round(4).tolist()})
    data = {"meta": {"name": name, "tofu": tofu, "label": tofu, "lift_mm": lift * 1000, "n": len(base_pts), "n_rest": len(rest),
                     "faces": tri.astype(int).tolist(),
                     "note": "procedural Gaussian splats from iCANN-GNN surface"},
            "frames": out}
    p = OUT / f"{name}.json"
    p.write_text(json.dumps(data), encoding="utf-8")
    print(p, len(out), "frames", len(base_pts), "splats")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for tofu in ("silken", "firm", "extrafirm"):
        export(ROOT / f"artifacts/p2/gnn/grasp_high_{tofu}.npz", 0.035, f"block_{tofu}", tofu)
    export(ROOT / "artifacts/p2/gnn/cyl_grasp_high.npz", 0.035, "cylinder_firm", "firm")
