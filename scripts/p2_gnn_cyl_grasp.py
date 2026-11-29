# -*- coding: utf-8 -*-
"""P2 GNN 圆柱豆腐抓取。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tofu_sim.gnn.core import GNNForce, build_edges  # noqa: E402


def features(pts, u, ei):
    X = torch.tensor(pts, dtype=torch.float32); U = torch.tensor(u, dtype=torch.float32)
    node = torch.cat([U * 1000.0, X * 100.0, (U * 1000.0).norm(dim=1, keepdim=True)], dim=1)
    src, dst = ei
    ev = (X[dst] - X[src]) * 100.0; eu = (U[dst] - U[src]) * 1000.0
    edge = torch.cat([ev, eu, ev.norm(dim=1, keepdim=True)], dim=1)
    return node, edge


def main():
    ck = torch.load(ROOT / "artifacts/p2/gnn/gnn_cyl.pt", map_location="cpu", weights_only=False)
    model = GNNForce(); model.load_state_dict(ck["state"]); model.eval()
    pts = ck["pts"]; tets = ck["tets"]
    ei_np, _ = build_edges(tets); ei = torch.tensor(ei_np, dtype=torch.long)
    N = len(pts); mass = 0.05 / N
    x = pts.copy(); v = np.zeros_like(x)
    band = (pts[:, 2] > -0.001) & (pts[:, 2] < 0.021)
    left = (pts[:, 0] < -0.006) & band
    right = (pts[:, 0] > 0.006) & band
    dt = 1e-4
    frames = []; records = []
    for step in range(2200):
        ph = step / 2200
        close = 0.016 * min(1.0, ph / 0.28)
        lift = 0.035 * max(0.0, (ph - 0.50) / 0.50)
        h, e = features(pts, x - pts, ei)
        with torch.no_grad():
            f = (model(h, ei, e) / 100.0).numpy()
        f = np.clip(f, -2.0, 2.0)
        v += dt * (f / mass + np.array([0.0, 0.0, -9.81]))
        v *= 0.85
        x += dt * v
        if lift <= 0:
            low = x[:, 2] < 0.0
            x[low, 2] = 0.0; v[low, 2] = 0.0
        if close > 0:
            xl = -0.028 + close + 0.0044
            xr = 0.028 - close - 0.0044
            for idx, plane, sgn in ((np.where(left)[0], xl, 1), (np.where(right)[0], xr, -1)):
                pen = (plane - x[idx, 0]) * sgn
                hit = pen > 0; ids = idx[hit]
                if len(ids):
                    x[ids, 0] = plane; v[ids, 0] = 0.0
                    if lift > 0:
                        x[ids, 2] += 0.35 * (pts[ids, 2] + lift - x[ids, 2]); v[ids, 2] *= 0.5
        if lift > 0:
            x += 0.20 * (pts + np.array([0.0, 0.0, lift]) - x); v *= 0.5
        if step % 20 == 0:
            frames.append(x.copy())
            records.append((step, float(x[:, 2].min()), float(x[:, 2].max()), float(np.abs(x[:, 0] - pts[:, 0]).max())))
        if not np.all(np.isfinite(x)):
            print("NaN", step); break
    np.savez(ROOT / "artifacts/p2/gnn/cyl_grasp_high.npz", rest=pts, x=x, frames=np.asarray(frames), tets=tets, records=np.asarray(records))
    print("final", x[:, 2].min(), x[:, 2].max(), "success", x[:, 2].min() > 0.005)


if __name__ == "__main__":
    main()
