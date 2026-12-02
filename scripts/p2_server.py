# -*- coding: utf-8 -*-
"""P2 交互服务器：力输入 → XPBD+iCANN+GNN → frames JSON。"""

from __future__ import annotations

import json
import sys
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "data/extracted/model_training"))
from p2_xpbd_gnn import GNN  # noqa: E402
from tofu_sim.sim.icann_fem import ICANNFem, FemState  # noqa: E402

import meshio

DT = 0.02
N_FRAMES = 80
LOCK = threading.Lock()


def boundary_faces(tets):
    d = {}
    for t in tets:
        for a, b, c in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)):
            k = tuple(sorted((int(t[a]), int(t[b]), int(t[c]))))
            d[k] = d.get(k, 0) + 1
    return np.asarray([k for k, v in d.items() if v == 1], dtype=np.int64)


def build():
    z = np.load(ROOT / "artifacts/p2/phys/control_xpbd.npz")
    fr = z["frames"].astype(np.float32); rest = z["rest"].astype(np.float32)
    m = meshio.read(ROOT / "assets/mujoco/tofu_block_coarse.msh")
    tets = np.asarray([c.data for c in m.cells if c.type == "tetra"][0], int)
    n = len(rest)
    edges = []
    for i in range(n):
        for j in range(i + 1, n):
            if np.linalg.norm(rest[j] - rest[i]) < 0.011:
                edges.append((i, j))
    edges = np.asarray(edges); L0 = np.linalg.norm(rest[edges[:, 1]] - rest[edges[:, 0]], axis=1)
    ctrl0 = np.array([[sx, y, zc] for sx in (-.011, .011) for zc in (.004, .010, .016)
                      for y in (-.006, 0, .006)], np.float32)
    ce = []
    for side in (-1, 1):
        for j in np.where((np.sign(rest[:, 0]) == side) & (np.abs(rest[:, 0]) > .012) &
                          (rest[:, 2] > .001) & (rest[:, 2] < .019) & (np.abs(rest[:, 1]) < .008))[0]:
            cand = np.where(np.sign(ctrl0[:, 0]) == side)[0]
            ci = cand[np.argmin(np.linalg.norm(ctrl0[cand] - rest[j], axis=1))]
            ce.append((int(ci), int(j)))
    ce = np.asarray(ce); crest = np.linalg.norm(ctrl0[ce[:, 0]] - rest[ce[:, 1]], axis=1)
    cal = json.loads((ROOT / "artifacts/p2/phys/icann_calib.json").read_text())
    E = abs(cal["firm"]["E_MPa"])
    alpha = np.clip(1.0 / (E * 1e6 * 0.000225 / L0 * DT * DT), 0.0, 10.0)
    fem = ICANNFem("firm"); fem.elem = tets; fem.rest = rest
    X = rest[tets]
    Dm = np.stack([X[:, 1] - X[:, 0], X[:, 2] - X[:, 0], X[:, 3] - X[:, 0]], 2)
    fem.Dm_inv = np.linalg.inv(Dm); fem.V0 = np.abs(np.linalg.det(Dm)) / 6
    fem.free = np.ones(n, bool); fem.bodyid = np.arange(n); fem.dofadr = np.arange(3 * n).reshape(n, 3)
    fem.state = FemState(np.repeat(np.eye(3)[None], len(tets), 0), np.repeat(np.eye(3)[None], len(tets), 0))
    f_s = float(np.std([fem.forces_at(x)[0] for x in fr[:8]]) + 1e-6)
    ck = torch.load(ROOT / "artifacts/p2/phys/xpbd_gnn.pt", map_location="cpu", weights_only=False)
    model = GNN(); model.load_state_dict(ck["state"]); model.eval()
    Hm = np.asarray(ck["Hm"]).reshape(-1); Hs = np.asarray(ck["Hs"]).reshape(-1)
    Em = np.asarray(ck["Em"]).reshape(-1); Es = np.asarray(ck["Es"]).reshape(-1)
    tri = boundary_faces(tets)
    return dict(fr=fr, rest=rest, tets=tets, edges=edges, L0=L0, ctrl0=ctrl0, ce=ce, crest=crest,
                alpha=alpha, fem=fem, f_s=f_s, model=model, Hm=Hm, Hs=Hs, Em=Em, Es=Es,
                rs=float(ck["rs"]), tri=tri, ei=torch.tensor(np.stack([edges[:, 0], edges[:, 1]]), dtype=torch.long))


S = None


def xpbd_step(x, v, ctrl, iters=8, alpha=None):
    xp = x + v * DT
    e0, e1 = S["edges"][:, 0], S["edges"][:, 1]
    for _ in range(iters):
        d = xp[e1] - xp[e0]; L = np.linalg.norm(d, axis=1) + 1e-12
        corr = ((L - S["L0"]) / (1.0 + S["alpha"]) / L * 0.10)[:, None] * d
        np.add.at(xp, e0, corr); np.add.at(xp, e1, -corr)
        for k, (ci, j) in enumerate(S["ce"]):
            dd = xp[j] - ctrl[ci]; LL = np.linalg.norm(dd)
            if LL > 1e-9:
                xp[j] -= (LL - S["crest"][k]) / LL * dd * 0.5
        xp[:, 2] = np.maximum(xp[:, 2], 0)
    return xp


def ctrl_for(force, k):
    ph = k / (N_FRAMES - 1)
    squeeze = min(force / 3.5, 1.0) * 0.004 if force > 0 else 0.0
    lift = 0.035 * max(0.0, min(1.0, (force - 0.5) / 1.5)) * max(0.0, (ph - 0.30) / 0.70)
    c = S["ctrl0"].copy()
    c[:, 0] -= np.sign(c[:, 0]) * squeeze
    c[:, 2] += lift
    return c


def simulate(force):
    rest = S["rest"]; n = len(rest)
    x = rest.copy(); v = np.zeros_like(x)
    ctrl_all = [ctrl_for(force, k) for k in range(N_FRAMES)]
    out = []
    with torch.no_grad():
        for k in range(N_FRAMES):
            ctrl = ctrl_all[k]; xprev = x.copy()
            xb = xpbd_step(x, v, ctrl)
            fc = np.asarray(S["fem"].forces_at(x)[0]) / S["f_s"]
            hn = (np.concatenate([x - rest, rest * 50, v * 100, np.tile(ctrl.mean(0), (n, 1)), fc], 1) - S["Hm"]) / S["Hs"]
            d = x[S["edges"][:, 1]] - x[S["edges"][:, 0]]
            dr = rest[S["edges"][:, 1]] - rest[S["edges"][:, 0]]
            he = (np.concatenate([d * 100, dr * 100,
                                  (np.linalg.norm(d, axis=1) / np.linalg.norm(dr, axis=1))[:, None]], 1) - S["Em"]) / S["Es"]
            r = S["model"](torch.tensor(hn, dtype=torch.float32), torch.tensor(he, dtype=torch.float32),
                           S["ei"]).numpy() * S["rs"]
            r = np.clip(r, -0.001, 0.001)
            x = xb + 0.5 * r
            x[:, 2] = np.clip(x[:, 2], 0, 0.2)
            v = 0.5 * v + 0.5 * (x - xprev) / DT
            v = np.clip(v, -1, 1)
            pts = np.vstack([x, x[S["tri"]].mean(1)])
            lift = max(0.0, float(x[:, 2].min()))
            base = np.vstack([rest, rest[S["tri"]].mean(1)])
            u = pts - (base + np.array([0.0, 0.0, lift]))
            sq = np.abs(u[:, 0]) / 0.003
            col = np.zeros((len(pts), 3)); col[:, 0] = .94 - .05 * sq
            col[:, 1] = .86 - .30 * np.clip(sq, 0, 1); col[:, 2] = .70 - .45 * np.clip(sq, 0, 1)
            if force > 5.0:
                col = col * 0.5 + np.array([0.95, 0.12, 0.10]) * 0.5
            out.append({"points": pts.round(5).tolist(), "colors": np.clip(col, .05, 1).round(3).tolist(),
                        "ctrl": ctrl.round(6).tolist()})
    meta = {"name": "interactive XPBD+iCANN+GNN", "faces": S["tri"].tolist(), "n_rest": n,
            "force": force, "lift_mm": round(float(np.asarray(out[-1]["points"])[:n, 2].min()) * 1000, 1)}
    return {"meta": meta, "frames": out}


class H(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(ROOT / "web"), **kw)

    def log_message(self, *a):
        pass

    def do_POST(self):
        if self.path != "/simulate":
            self.send_error(404); return
        try:
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n) or b"{}")
            force = float(body.get("force", 2.0))
            with LOCK:
                data = simulate(force)
            raw = json.dumps(data).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw))); self.end_headers(); self.wfile.write(raw)
        except Exception as e:
            import traceback; traceback.print_exc()
            self.send_error(500, str(e))


def main():
    global S
    S = build()
    port = 8010
    print("serving http://127.0.0.1:%d/p2_phys/" % port, flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()


if __name__ == "__main__":
    main()
