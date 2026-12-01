# -*- coding: utf-8 -*-
"""导出 MeshGraphNet+iCANN 豆腐轨迹为 Web 3D 查看器帧。"""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "web/p2_phys"


def boundary_faces(tets):
    d = {}
    for t in tets:
        for a, b, c in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)):
            k = tuple(sorted((int(t[a]), int(t[b]), int(t[c]))))
            d[k] = d.get(k, 0) + 1
    return np.asarray([k for k, v in d.items() if v == 1], dtype=np.int64)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    z = np.load(ROOT / "artifacts/p2/phys/xpbd_gnn_teacher.npz")
    frames = z["frames"]; rest = z["rest"]
    import meshio
    mm = meshio.read(ROOT / "assets/mujoco/tofu_block_coarse.msh")
    tets = np.asarray([c.data for c in mm.cells if c.type == "tetra"][0], dtype=int)
    tri = boundary_faces(tets)
    base = np.vstack([rest, rest[tri].mean(1)])
    ctrl_base = np.array([[sx, y, zc] for sx in (-0.011, 0.011)
                          for zc in (0.004, 0.010, 0.016)
                          for y in (-0.006, 0.0, 0.006)], dtype=np.float32)
    out = []
    for x in frames:
        pts = np.vstack([x, x[tri].mean(1)])
        lift = max(0.0, float(x[:, 2].min()))
        ctrl = ctrl_base.copy(); ctrl[:, 2] += lift
        u = pts - (base + np.array([0.0, 0.0, lift]))
        sq = np.abs(u[:, 0]) / 0.003
        col = np.zeros((len(pts), 3))
        col[:, 0] = 0.94 - 0.05 * sq
        col[:, 1] = 0.86 - 0.30 * sq
        col[:, 2] = 0.70 - 0.45 * sq
        out.append({"points": pts.astype(np.float32).round(6).tolist(),
                    "colors": np.clip(col, 0.05, 1).astype(np.float32).round(4).tolist(),
                    "ctrl": ctrl.astype(np.float32).round(6).tolist()})
    data = {"meta": {"name": "MGN+iCANN tofu", "lift_mm": 35, "n_rest": len(rest),
                     "faces": tri.astype(int).tolist(),
                     "note": "MeshGraphNet teacher-forced + iCANN features; control-point pull"},
            "frames": out}
    (OUT / "frames.json").write_text(json.dumps(data), encoding="utf-8")
    print("saved", len(out), "frames", len(base), "splats")


if __name__ == "__main__":
    main()
