# -*- coding: utf-8 -*-
"""生成 iCANN 力数据并训练豆腐 GNN 代理。"""

from __future__ import annotations

import sys
from pathlib import Path

import argparse
import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "data/extracted/model_training"))
from tofu_sim.sim.icann_fem import ICANNFem, FemState  # noqa: E402
from tofu_sim.gnn.core import GNNForce, build_edges  # noqa: E402


def build_fem():
    import meshio
    m = meshio.read(ROOT / "assets/mujoco/tofu_block_coarse.msh")
    pts = np.asarray(m.points, dtype=float)
    tets = np.asarray([c.data for c in m.cells if c.type == "tetra"][0], dtype=int)
    fem = ICANNFem("firm")
    fem.elem = tets; fem.rest = pts
    X = pts[tets]
    Dm = np.stack([X[:, 1] - X[:, 0], X[:, 2] - X[:, 0], X[:, 3] - X[:, 0]], axis=2)
    fem.Dm_inv = np.linalg.inv(Dm)
    fem.V0 = np.abs(np.linalg.det(Dm)) / 6.0
    fem.free = np.ones(len(pts), dtype=bool)
    fem.bodyid = np.arange(len(pts)); fem.dofadr = np.arange(3 * len(pts)).reshape(len(pts), 3)
    fem.state = FemState(np.repeat(np.eye(3)[None], len(tets), axis=0),
                         np.repeat(np.eye(3)[None], len(tets), axis=0))
    return fem, pts, tets


def make_data(fem, pts, n=300, seed=0):
    import jax
    import jax.numpy as jnp
    elem = jnp.asarray(fem.elem); Dm_inv = jnp.asarray(fem.Dm_inv); V0 = jnp.asarray(fem.V0)
    Cprev = jnp.asarray(fem.state.C_prev); Uv = jnp.asarray(fem.state.Uv)
    pk2v = jax.vmap(lambda Cp, U, C: fem._step_one(Cp, U, C, 0.0)[0])
    N = len(pts)

    @jax.jit
    def force(xf):
        x = xf.reshape(N, 3); Xe = x[elem]
        Ds = jnp.stack([Xe[:, 1] - Xe[:, 0], Xe[:, 2] - Xe[:, 0], Xe[:, 3] - Xe[:, 0]], axis=2)
        F = Ds @ Dm_inv
        C = jnp.einsum("mji,mjk->mik", F, F)
        PK2 = pk2v(Cprev, Uv, C); P = F @ PK2
        G = jnp.transpose(Dm_inv, (0, 2, 1))
        grads = jnp.concatenate([-(G[:, 0] + G[:, 1] + G[:, 2])[:, None, :], G], axis=1)
        f = -V0[:, None, None] * jnp.einsum("mij,mkj->mki", P, grads)
        return jnp.zeros((N, 3)).at[elem.reshape(-1)].add(f.reshape(-1, 3))

    rng = np.random.default_rng(seed)
    us = []; fs = []
    for k in range(n):
        u = np.zeros((N, 3))
        for d in range(3):
            for f in range(1, 4):
                ph = rng.uniform(0, 2 * np.pi, 3)
                amp = 0.0015 / f
                u[:, d] += amp * np.sin(f * np.pi * pts[:, 0] / 0.03 + ph[0]) * np.cos(f * np.pi * pts[:, 1] / 0.03 + ph[1])
        if k < 20:
            u *= 0.1
        us.append(u)
        fs.append(np.asarray(force(jnp.asarray((pts + u).reshape(-1)))))
    return np.asarray(us, dtype=np.float32), np.asarray(fs, dtype=np.float32)


def features(pts, u, edge_index, tets):
    X = torch.tensor(pts, dtype=torch.float32)
    U = torch.tensor(u, dtype=torch.float32)
    n = X.shape[0]
    node = torch.cat([U * 1000.0, X * 100.0, (U * 1000.0).norm(dim=1, keepdim=True)], dim=1)
    src, dst = edge_index
    ev = (X[dst] - X[src]) * 100.0
    eu = (U[dst] - U[src]) * 1000.0
    edge = torch.cat([ev, eu, ev.norm(dim=1, keepdim=True)], dim=1)
    return node, edge


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tofu", default="firm", choices=["silken","firm","extrafirm"]); a = ap.parse_args()
    fem, pts, tets = build_fem()
    fem = ICANNFem(a.tofu); fem.elem = tets; fem.rest = pts
    X = pts[tets]; Dm = np.stack([X[:,1]-X[:,0],X[:,2]-X[:,0],X[:,3]-X[:,0]],axis=2)
    fem.Dm_inv = np.linalg.inv(Dm); fem.V0 = np.abs(np.linalg.det(Dm))/6.0
    fem.free = np.ones(len(pts),dtype=bool); fem.bodyid=np.arange(len(pts)); fem.dofadr=np.arange(3*len(pts)).reshape(len(pts),3)
    fem.state = FemState(np.repeat(np.eye(3)[None],len(tets),axis=0),np.repeat(np.eye(3)[None],len(tets),axis=0))
    edge_index, edges = build_edges(tets)
    ei = torch.tensor(edge_index, dtype=torch.long)
    data_path = ROOT / f"artifacts/p2/gnn/gnn_data_{a.tofu}.npz"
    if data_path.exists():
        z = np.load(data_path); us, fs = z["u"], z["f"]
    else:
        us, fs = make_data(fem, pts)
        np.savez(data_path, u=us, f=fs)
    mask = np.isfinite(fs).all(axis=(1, 2))
    us = us[mask]; fs = fs[mask]
    print("data", us.shape, fs.shape, "valid", int(mask.sum()), flush=True)
    ntr = int(0.85 * len(us)); train = range(ntr); test = range(ntr, len(us))
    model = GNNForce()
    opt = torch.optim.Adam(model.parameters(), lr=5e-4)
    lossf = nn.MSELoss()
    for ep in range(250):
        model.train(); opt.zero_grad(); loss = 0.0
        for i in train:
            h, e = features(pts, us[i], ei, tets)
            pred = model(h, ei, e)
            y = torch.tensor(fs[i], dtype=torch.float32) * 100.0
            loss = loss + lossf(pred, y)
        loss = loss / len(train); loss.backward(); opt.step()
        if ep % 25 == 0:
            with torch.no_grad():
                h, e = features(pts, us[list(test)[0]], ei, tets)
                pred = model(h, ei, e); y = torch.tensor(fs[list(test)[0]], dtype=torch.float32) * 100.0
                print(ep, float(loss), "test", float(lossf(pred, y)), flush=True)
    torch.save({"state": model.state_dict(), "pts": pts, "tets": tets}, ROOT / f"artifacts/p2/gnn/gnn_{a.tofu}.pt")


if __name__ == "__main__":
    main()
