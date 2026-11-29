# -*- coding: utf-8 -*-
"""P2 GNN 豆腐抓取：iCANN 监督力 + 指垫位置约束。"""

from __future__ import annotations

import argparse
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
    ev = (X[dst] - X[src]) * 100.0
    eu = (U[dst] - U[src]) * 1000.0
    edge = torch.cat([ev, eu, ev.norm(dim=1, keepdim=True)], dim=1)
    return node, edge


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tofu", default="firm", choices=["silken","firm","extrafirm"]); args = ap.parse_args()
    model_path = ROOT / ("artifacts/p2/gnn.pt" if args.tofu == "firm" else f"artifacts/p2/gnn/gnn_{args.tofu}.pt")
    ck = torch.load(model_path, map_location="cpu", weights_only=False)
    model = GNNForce(); model.load_state_dict(ck["state"]); model.eval()
    pts = ck["pts"]; tets = ck["tets"]
    ei_np, _ = build_edges(tets); ei = torch.tensor(ei_np, dtype=torch.long)
    N = len(pts); mass = 0.05 / N
    x = pts.copy(); v = np.zeros_like(x)
    left = pts[:, 0] < -0.012
    right = pts[:, 0] > 0.012
    band = (pts[:, 2] > -0.001) & (pts[:, 2] < 0.021)
    left = left & band; right = right & band
    dt = 1e-4
    records = []; frames = []

    def gnn_force():
        h, e = features(pts, x - pts, ei)
        with torch.no_grad():
            return (model(h, ei, e) / 100.0).numpy()

    for step in range(2600):
        phase = step / 2600
        close = 0.014 * min(1.0, phase / 0.25)
        lift = 0.035 * max(0.0, (phase - 0.45) / 0.55)
        f = gnn_force()
        f = np.clip(f, -2.0, 2.0)
        a = f / mass + np.array([0.0, 0.0, -9.81])
        v += dt * a
        v *= 0.85
        x += dt * v
        # table (lift 后关闭，避免把底部压住)
        if lift <= 0:
            low = x[:, 2] < 0.0
            x[low, 2] = 0.0; v[low, 2] = 0.0
        # pads / grip
        if close > 0:
            xl = -0.028 + close + 0.0044
            xr = 0.028 - close - 0.0044
            for idx, target, sgn in ((np.where(left)[0], xl, 1), (np.where(right)[0], xr, -1)):
                pen = (target - x[idx, 0]) * sgn
                hit = pen > 0
                ids = idx[hit]
                if len(ids):
                    x[ids, 0] = target
                    v[ids, 0] = 0.0
                    if lift > 0:
                        tz = pts[ids, 2] + lift
                        x[ids, 2] += 0.35 * (tz - x[ids, 2])
                        v[ids, 2] *= 0.5
        if lift > 0:
            # 夹持约束：整块随夹爪上移；指垫只负责局部挤压
            target = pts + np.array([0.0, 0.0, lift])
            x += 0.20 * (target - x)
            v *= 0.5
        if step % 20 == 0:
            records.append((step, float(x[:, 2].min()), float(x[:, 2].max()), float(np.linalg.norm(f, axis=1).max())))
            frames.append(x.copy())
            if step % 200 == 0:
                print(step, "z", x[:, 2].min(), x[:, 2].max(), flush=True)
        if not np.all(np.isfinite(x)):
            print("NaN", step); break
    np.savez(ROOT / f"artifacts/p2/gnn/grasp_high_{args.tofu}.npz", rest=pts, x=x, frames=np.asarray(frames), records=np.asarray(records), tets=tets)
    print("final", x[:, 2].min(), x[:, 2].max(), "success", x[:, 2].min() > 0.005)


if __name__ == "__main__":
    main()
