# -*- coding: utf-8 -*-
"""MuJoCo flex 外挂 SVK 四面体 FEM。

MuJoCo 4.0.1 的 `flexcomp` 3D `<elasticity>` 在本机没有生成 passive force
（`flex_passive=0`）。这里用论文一致的 Saint Venant–Kirchhoff 模型，直接对
flex 顶点施加 `qfrc_applied`，接触/约束仍由 MuJoCo 处理。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SVKConfig:
    young: float = 26000.0
    poisson: float = 0.45
    damping: float = 10.0


class SVKFem:
    def __init__(self, model, config: SVKConfig):
        self.cfg = config
        self.elem = model.flex_elem.reshape(-1, 4)
        self.bodyid = model.flex_vertbodyid
        self.dofadr = model.body_dofadr[self.bodyid]
        self.rest = model.body_pos[self.bodyid].copy()
        self.n_vert = len(self.bodyid)
        self.V0 = self._rest_volumes()
        mu = config.young / (2.0 * (1.0 + config.poisson))
        lam = config.young * config.poisson / (
            (1.0 + config.poisson) * (1.0 - 2.0 * config.poisson)
        )
        self.mu, self.lam = mu, lam

    def _rest_volumes(self) -> np.ndarray:
        X = self.rest[self.elem]
        Dm = np.stack([X[:, 1] - X[:, 0], X[:, 2] - X[:, 0], X[:, 3] - X[:, 0]], axis=2)
        return np.abs(np.linalg.det(Dm)) / 6.0

    def forces(self, data) -> np.ndarray:
        X0 = self.rest[self.elem]
        x = data.xpos[self.bodyid][self.elem]
        Dm = np.stack([X0[:, 1] - X0[:, 0], X0[:, 2] - X0[:, 0], X0[:, 3] - X0[:, 0]], axis=2)
        Ds = np.stack([x[:, 1] - x[:, 0], x[:, 2] - x[:, 0], x[:, 3] - x[:, 0]], axis=2)
        Dm_inv = np.linalg.inv(Dm)
        F = Ds @ Dm_inv
        FtF = np.einsum("mji,mjk->mik", F, F)
        E = 0.5 * (FtF - np.eye(3))
        trE = np.trace(E, axis1=1, axis2=2)
        S = self.lam * trE[:, None, None] * np.eye(3) + 2.0 * self.mu * E
        P = F @ S  # first Piola
        G = np.transpose(Dm_inv, (0, 2, 1))  # columns are grad N1..N3
        grads = np.concatenate(
            [-(G[:, 0] + G[:, 1] + G[:, 2])[:, None, :], G], axis=1
        )
        # f_i = -V0 P grad_i
        f = -self.V0[:, None, None] * np.einsum("mij,mkj->mki", P, grads)
        out = np.zeros((self.n_vert, 3))
        np.add.at(out, self.elem.reshape(-1), f.reshape(-1, 3))
        # 顶点阻尼
        vel = data.qvel[self.dofadr[:, None] + np.arange(3)[None, :]]
        out -= self.cfg.damping * vel
        return out

    def apply(self, model, data) -> None:
        data.qfrc_applied[:] = 0.0
        f = self.forces(data)
        for k in range(3):
            data.qfrc_applied[self.dofadr + k] += f[:, k]
