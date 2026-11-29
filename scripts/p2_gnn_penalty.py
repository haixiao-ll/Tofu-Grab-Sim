# -*- coding: utf-8 -*-
"""P2 GNN + 罚函数法向/摩擦接触（不使用整块位置约束）。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tofu_sim.gnn.core import GNNForce, build_edges  # noqa: E402


def feats(pts, u, ei):
    X = torch.tensor(pts, dtype=torch.float32); U = torch.tensor(u, dtype=torch.float32)
    node = torch.cat([U * 1000.0, X * 100.0, (U * 1000.0).norm(dim=1, keepdim=True)], dim=1)
    src, dst = ei
    ev = (X[dst] - X[src]) * 100.0; eu = (U[dst] - U[src]) * 1000.0
    edge = torch.cat([ev, eu, ev.norm(dim=1, keepdim=True)], dim=1)
    return node, edge


def main():
    ck = torch.load(ROOT / "artifacts/p2/gnn.pt", map_location="cpu", weights_only=False)
    model = GNNForce(); model.load_state_dict(ck["state"]); model.eval()
    pts = ck["pts"]; tets = ck["tets"]
    ei = torch.tensor(build_edges(tets)[0], dtype=torch.long)
    N = len(pts); mass = 0.05 / N
    x = pts.copy(); v = np.zeros_like(x)
    band = (pts[:, 2] > -0.001) & (pts[:, 2] < 0.021)
    left = (pts[:, 0] < -0.012) & band
    right = (pts[:, 0] > 0.012) & band
    dt = 2e-5; kn = 8000.0; kt = 4000.0; mu = 2.0
    zs = []
    for step in range(6000):
        ph = step / 6000
        close = 0.016 * min(1.0, ph / 0.30)
        lf = 0.035 * max(0.0, (ph - 0.50) / 0.50)
        h, e = feats(pts, x - pts, ei)
        with torch.no_grad():
            f = (model(h, ei, e) / 100.0).numpy()
        f = np.clip(f, -2, 2)
        v += dt * (f / mass + np.array([0.0, 0.0, -9.81]))
        x += dt * v
        # table penalty
        below = x[:, 2] < 0
        fz = -kn * x[below, 2]
        x[below, 2] = 0.0
        v[below, 2] = np.maximum(v[below, 2], 0.0)
        # pads
        xl = -0.028 + close + 0.0044
        xr = 0.028 - close - 0.0044
        for mask, plane, sgn in ((left, xl, 1), (right, xr, -1)):
            ids = np.where(mask)[0]
            pen = (plane - x[ids, 0]) * sgn
            hit = pen > 0
            ids = ids[hit]; pen = pen[hit]
            if len(ids):
                nn = kn * pen
                v[ids, 0] += sgn * nn * dt / mass
                # friction opposes relative vertical slip; pad moves up at lf rate
                rel = v[ids, 2] - (lf / (0.5 * 6000 * dt) if lf > 0 else 0.0)
                ft = np.clip(-kt * rel * dt / mass, -mu * nn, mu * nn)
                v[ids, 2] += ft * dt / mass
        x += 0.0
        if step % 200 == 0:
            zs.append((step, float(x[:, 2].min()), float(x[:, 2].max())))
            print(zs[-1], flush=True)
        if not np.all(np.isfinite(x)):
            print("NaN", step); break
    np.savez(ROOT / "artifacts/p2/gnn/penalty_contact.npz", x=x, rest=pts, tets=tets, zs=np.asarray(zs))
    print("final", x[:, 2].min(), x[:, 2].max())


if __name__ == "__main__":
    main()
