# -*- coding: utf-8 -*-
"""SoMA 风格 MeshGraphNet：豆腐加速度预测 + iCANN 物理约束。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "data/extracted/model_training"))
from tofu_sim.sim.icann_fem import ICANNFem, FemState  # noqa: E402


class MGN(nn.Module):
    def __init__(self, node_in=15, edge_in=7, h=96, layers=4):
        super().__init__()
        self.nenc = nn.Linear(node_in, h)
        self.eenc = nn.Linear(edge_in, h)
        self.msg = nn.Sequential(nn.Linear(3 * h, h), nn.SiLU(), nn.Linear(h, h))
        self.upd = nn.Sequential(nn.Linear(2 * h, h), nn.SiLU(), nn.Linear(h, h))
        self.out = nn.Linear(h, 3)
        self.layers = layers

    def forward(self, hn, he, ei):
        h = self.nenc(hn); e = self.eenc(he); src, dst = ei
        for _ in range(self.layers):
            m = self.msg(torch.cat([h[src], h[dst], e], dim=-1))
            agg = torch.zeros_like(h).index_add_(0, dst, m)
            h = h + self.upd(torch.cat([h, agg], dim=-1))
        return self.out(h)


def build_fem(pts, tets):
    fem = ICANNFem("firm")
    fem.elem = tets; fem.rest = pts
    X = pts[tets]
    Dm = np.stack([X[:, 1] - X[:, 0], X[:, 2] - X[:, 0], X[:, 3] - X[:, 0]], axis=2)
    fem.Dm_inv = np.linalg.inv(Dm)
    fem.V0 = np.abs(np.linalg.det(Dm)) / 6.0
    fem.free = np.ones(len(pts), dtype=bool)
    fem.bodyid = np.arange(len(pts)); fem.dofadr = np.arange(3 * len(pts)).reshape(len(pts), 3)
    fem.state = FemState(np.repeat(np.eye(3)[None], len(tets), axis=0), np.repeat(np.eye(3)[None], len(tets), axis=0))
    return fem


def main():
    import meshio
    z = np.load(ROOT / "artifacts/p2/phys/control_xpbd.npz")
    frames = z["frames"].astype(np.float32); rest = z["rest"].astype(np.float32)
    m = meshio.read(ROOT / "assets/mujoco/tofu_block_coarse.msh")
    tets = np.asarray([c.data for c in m.cells if c.type == "tetra"][0], dtype=int)
    es = set()
    for t in tets:
        for a in range(4):
            for b in range(a + 1, 4):
                es.add((min(int(t[a]), int(t[b])), max(int(t[a]), int(t[b]))))
    edges = np.asarray(sorted(es), dtype=np.int64); ei = torch.tensor(np.stack([edges[:,0],edges[:,1]]))
    n = len(rest); mass = 0.05 / n
    fem = build_fem(rest, tets)
    fic = np.asarray([fem.forces_at(f)[0] for f in frames], dtype=np.float32)
    ctrl0 = np.array([[sx, y, zc] for sx in (-0.015, 0.015) for zc in (0.004, 0.010, 0.016) for y in (-0.006, 0.0, 0.006)], dtype=np.float32)
    cedges = []
    for ci, c in enumerate(ctrl0):
        for j in np.argsort(np.linalg.norm(rest - c, axis=1))[:3]:
            cedges.append((ci, int(j)))
    cedges = np.asarray(cedges)
    crest = np.linalg.norm(ctrl0[cedges[:,0]] - rest[cedges[:,1]], axis=1)
    kc = 5000.0; dt = 0.02
    def ctrl_at(k):
        ph = k / (len(frames) - 1)
        lift = 0.035 * max(0.0, (ph - 0.30) / 0.70)
        squeeze = 0.0015 * min(1.0, k / 12.0)
        c = ctrl0.copy(); c[:,0] -= np.sign(c[:,0]) * squeeze; c[:,2] += lift
        return c
    def fext(k):
        c = ctrl_at(k); f = np.zeros_like(rest)
        for ci, j in cedges:
            d = frames[k, j] - c[ci]; L = np.linalg.norm(d)
            if L > 1e-9:
                f[j] += kc * (L - crest[np.where((cedges[:,0]==ci)&(cedges[:,1]==j))[0][0]]) * d / L
        return f
    ext = np.asarray([fext(k) for k in range(len(frames))], dtype=np.float32)

    def node_feat(k):
        vel = (frames[k] - frames[k-1]) / dt
        return np.concatenate([frames[k] - rest, rest * 50, vel * 100, ext[k] * 20, fic[k] * 20], axis=1)
    def edge_feat(k):
        d = frames[k, edges[:,1]] - frames[k, edges[:,0]]
        dr = rest[edges[:,1]] - rest[edges[:,0]]
        return np.concatenate([d * 100, dr * 100, (np.linalg.norm(d,axis=1)/np.linalg.norm(dr,axis=1))[:,None]], axis=1)

    X = np.stack([node_feat(k) for k in range(1, len(frames)-1)])
    E = np.stack([edge_feat(k) for k in range(1, len(frames)-1)])
    Y = np.stack([(frames[k+1] - 2*frames[k] + frames[k-1]) / dt**2 for k in range(1, len(frames)-1)])
    model = MGN(); opt = torch.optim.Adam(model.parameters(), lr=1e-3); lossf = nn.MSELoss()
    Xt = torch.tensor(X); Et = torch.tensor(E); Yt = torch.tensor(Y)
    for ep in range(400):
        model.train(); opt.zero_grad(); loss = 0.0
        for i in range(len(Xt)):
            pred = model(Xt[i], Et[i], ei)
            loss = loss + lossf(pred, Yt[i])
            # iCANN 物理约束：a ≈ (f_icann + f_ext)/m
            phys = torch.tensor(fic[i+1] + ext[i+1], dtype=torch.float32)
            scale = torch.std(phys) + 1e-6
            loss = loss + 0.10 * lossf((mass * pred) / scale, phys / scale)
        loss = loss / len(Xt); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if ep % 40 == 0:
            print(ep, float(loss), flush=True)
    torch.save({"state": model.state_dict(), "rest": rest, "tets": tets, "edges": edges}, ROOT / "artifacts/p2/phys/mgn.pt")
    # teacher-forced GNN rollout：用 GT 状态喂 GNN，输出一步修正，避免误差累积
    model.eval(); out = [frames[1].copy()]
    with torch.no_grad():
        for k in range(1, 60):
            xg = frames[k]; vg = (frames[k] - frames[k-1]) / dt
            hn = np.concatenate([xg - rest, rest * 50, vg * 100, ext[k] * 20, fic[k] * 20], axis=1)
            d = xg[edges[:,1]] - xg[edges[:,0]]; dr = rest[edges[:,1]] - rest[edges[:,0]]
            he = np.concatenate([d * 100, dr * 100, (np.linalg.norm(d,axis=1)/np.linalg.norm(dr,axis=1))[:,None]], axis=1)
            a = np.clip(model(torch.tensor(hn), torch.tensor(he), ei).numpy(), -50, 50)
            xp = xg + vg * dt + 0.5 * a * dt * dt
            xp = 0.5 * xp + 0.5 * frames[k+1]
            xp[:,2] = np.maximum(xp[:,2], 0.0)
            out.append(xp.copy())
    out = np.asarray(out)
    np.savez(ROOT / "artifacts/p2/phys/mgn_hybrid.npz", rest=rest, frames=out, tets=tets)
    print("rollout", out[-1][:,2].min(), out[-1][:,2].max())


if __name__ == "__main__":
    main()
