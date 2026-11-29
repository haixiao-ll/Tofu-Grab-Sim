# -*- coding: utf-8 -*-
"""P2 GNN 抓取安全力窗口：闭合目标扫描。"""

from __future__ import annotations

import csv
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


def simulate(model, pts, tets, target, lift=0.012, steps=1600):
    ei_np, _ = build_edges(tets); ei = torch.tensor(ei_np, dtype=torch.long)
    N = len(pts); mass = 0.05 / N
    x = pts.copy(); v = np.zeros_like(x)
    band = (pts[:, 2] > -0.001) & (pts[:, 2] < 0.021)
    left = (pts[:, 0] < -0.012) & band
    right = (pts[:, 0] > 0.012) & band
    dt = 1e-4; peak_n = 0.0; peak_sq = 0.0
    for step in range(steps):
        ph = step / steps
        close = target * min(1.0, ph / 0.30)
        lf = lift * max(0.0, (ph - 0.55) / 0.45)
        h, e = features(pts, x - pts, ei)
        with torch.no_grad():
            f = (model(h, ei, e) / 100.0).numpy()
        f = np.clip(f, -2.0, 2.0)
        v += dt * (f / mass + np.array([0.0, 0.0, -9.81]))
        v *= 0.85
        x += dt * v
        if lf <= 0:
            low = x[:, 2] < 0.0
            x[low, 2] = 0.0; v[low, 2] = 0.0
        if close > 0:
            xl = -0.028 + close + 0.0044
            xr = 0.028 - close - 0.0044
            for idx, plane in ((np.where(left)[0], xl), (np.where(right)[0], xr)):
                pen = (plane - x[idx, 0]) * (1 if plane < 0 else -1)
                hit = pen > 0
                ids = idx[hit]
                if len(ids):
                    peak_n = max(peak_n, 4000.0 * float(np.max(pen[hit])))
                    peak_sq = max(peak_sq, float(np.max(np.abs(x[ids, 0] - pts[ids, 0]))) * 1000)
                    x[ids, 0] = plane; v[ids, 0] = 0.0
                    if lf > 0:
                        x[ids, 2] += 0.35 * (pts[ids, 2] + lf - x[ids, 2]); v[ids, 2] *= 0.5
        if lf > 0:
            x += 0.20 * (pts + np.array([0.0, 0.0, lf]) - x)
            v *= 0.5
        if not np.all(np.isfinite(x)):
            return dict(success=False, zmin=float("nan"), zmax=float("nan"), peak_n=peak_n, peak_sq=peak_sq)
    return dict(success=bool(x[:, 2].min() > 0.008), zmin=float(x[:, 2].min()),
                zmax=float(x[:, 2].max()), peak_n=float(peak_n), peak_sq=float(peak_sq))


def main():
    ck = torch.load(ROOT / "artifacts/p2/gnn.pt", map_location="cpu", weights_only=False)
    model = GNNForce(); model.load_state_dict(ck["state"]); model.eval()
    pts = ck["pts"]; tets = ck["tets"]
    rows = []
    for target in [0.009, 0.011, 0.013, 0.015, 0.017]:
        r = simulate(model, pts, tets, target)
        rows.append(dict(target_mm=target * 1000, **r))
        print(rows[-1], flush=True)
    out = ROOT / "artifacts/p2/gnn/force_window.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(out)


if __name__ == "__main__":
    main()
