# -*- coding: utf-8 -*-
"""P2 GNN + XPBD 指垫接触/摩擦：不使用整块位置约束。"""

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
    left = np.where((pts[:, 0] < -0.012) & band)[0]
    right = np.where((pts[:, 0] > 0.012) & band)[0]
    dt = 2e-4; steps = 4000; mu = 0.8; kn = 1.0
    records = []; frames = []
    for step in range(steps):
        ph = step / steps
        close = 0.014 * min(1.0, ph / 0.30)
        lift = 0.035 * max(0.0, (ph - 0.55) / 0.45)
        xl = -0.028 + close + 0.0044
        xr = 0.028 - close - 0.0044
        h, e = feats(pts, x - pts, ei)
        with torch.no_grad():
            f = (model(h, ei, e) / 100.0).numpy()
        f = np.clip(f, -2.0, 2.0)
        v += dt * (f / mass + np.array([0.0, 0.0, -9.81]))
        v *= 0.92
        xnew = x + dt * v
        # XPBD table
        below = xnew[:, 2] < 0
        xnew[below, 2] = 0.0
        # XPBD pads: normal projection + friction (position level)
        for ids, plane, sgn in ((left, xl, 1), (right, xr, -1)):
            pen = (plane - xnew[ids, 0]) * sgn
            hit = pen > 0
            hid = ids[hit]; cn = pen[hit]
            if len(hid):
                # normal: project out of pad
                xnew[hid, 0] = plane
                # friction: target vertical = initial + lift; cap by mu*normal penetration
                target = pts[hid, 2] + lift
                ct = target - xnew[hid, 2]
                dz = np.clip(ct, -mu * cn, mu * cn)
                xnew[hid, 2] += dz
        v = (xnew - x) / dt
        x = xnew
        if step % 20 == 0:
            records.append((step, float(x[:, 2].min()), float(x[:, 2].max()), float(close), float(lift)))
            frames.append(x.copy())
        if not np.all(np.isfinite(x)):
            print("NaN", step); break
    np.savez(ROOT / "artifacts/p2/gnn/xpbd_grasp.npz", rest=pts, x=x, frames=np.asarray(frames), tets=tets, records=np.asarray(records))
    print("final", x[:, 2].min(), x[:, 2].max(), "success", x[:, 2].min() > 0.008)


if __name__ == "__main__":
    main()
