# -*- coding: utf-8 -*-
"""iCANN-FEM：把论文 iCANN 本构逐 tet 接到 MuJoCo。

本模块不修改 MuJoCo 的 flex 弹性；它只计算每个 tet 的 iCANN PK2，
组装节点力后写入 `data.qfrc_applied`。接触/约束仍由 MuJoCo 处理。

依赖论文原始 `model_training` 代码（JAX 0.4.31），仅离线/参考使用。
"""

from __future__ import annotations

import os
import pickle
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
MODEL_ROOT = (ROOT / "data/extracted/model_training").resolve()
RUN = {"silken": "silken_2", "firm": "firm_3", "extrafirm": "extrafirm_2"}
WATER = {"silken": 0.92, "firm": 0.87, "extrafirm": 0.86}
PK2_NORM = {"silken": 5.9191, "firm": 67.9279, "extrafirm": 67.9279}


@dataclass
class FemState:
    C_prev: np.ndarray
    Uv: np.ndarray


def _import_original():
    cwd = os.getcwd()
    sys.path.insert(0, str(MODEL_ROOT))
    import jax
    import jax.numpy as jnp
    from jax.scipy.linalg import expm
    from build_network import iCANNve_feature_explicit_solid
    from helpers_material import (
        basic_invars,
        deviator_invars,
        generating_function_square_root,
        mod_deviator_invars,
        nye2ten,
    )
    os.chdir(cwd)

    return jax, jnp, expm, iCANNve_feature_explicit_solid, basic_invars, deviator_invars, \
        generating_function_square_root, mod_deviator_invars, nye2ten


class ICANNFem:
    def __init__(self, tofu: str):
        if tofu not in RUN:
            raise KeyError(tofu)
        self.tofu = tofu
        self.norm = PK2_NORM[tofu]
        jax, jnp, expm, model_cls, basic_invars, deviator_invars, gen_sqrt, mod_dev, nye2ten = _import_original()
        self.jax, self.jnp, self.expm = jax, jnp, expm
        self.basic_invars = basic_invars
        self.deviator_invars = deviator_invars
        self.gen_sqrt = gen_sqrt
        self.mod_dev = mod_dev
        self.nye2ten = nye2ten

        with (MODEL_ROOT / f"results/individual_model/tofu_{tofu}/weights/{RUN[tofu]}.pkl").open("rb") as f:
            params = pickle.load(f)
        model = model_cls([jax.random.PRNGKey(i) for i in range(4)])
        model.set_params(params)
        mat_c, mat_i = model.materials["CANN"], model.materials["iCANN"]
        self.psi_eq = mat_c.networks["CANN_Psi"]
        self.feat_eq = mat_c.networks["CANN_feature"]
        self.psi_neq = mat_i.networks["iCANNve_Psi"]
        self.feat_psi = mat_i.networks["iCANNve_feature_Psi"]
        self.omega = mat_i.networks["iCANNve_omega"]
        self.feat_omega = mat_i.networks["iCANNve_feature_omega"]
        feature = jnp.array([WATER[tofu]])
        self.w_eq = self.feat_eq.forward(feature)
        self.w_psi = self.feat_psi.forward(feature)
        self.w_om = self.feat_omega.forward(feature)

        self._build_kernels()
        self.model = None
        self.elem = self.bodyid = self.rest = self.dofadr = None
        self.X0 = self.Dm_inv = self.V0 = None
        self.state = None

    # ------------------------------------------------------------------
    def _build_kernels(self) -> None:
        jnp = self.jnp
        jax = self.jax

        def psi_eq(invars):
            return jnp.sum(self.w_eq * self.psi_eq.forward(invars))

        def psi_neq(invars):
            return jnp.sum(self.w_psi * self.psi_neq.forward(invars))

        def omega(invars_stress):
            return jnp.sum(self.w_om * self.omega.forward(invars_stress))

        self.grad_eq = jax.grad(psi_eq)
        self.grad_neq = jax.grad(psi_neq)
        self.grad_om = jax.grad(omega)

        def pk2(Ce, grad):
            I1, I2, I3, dI1, dI2, dI3 = self.basic_invars(Ce)
            d = grad(jnp.stack([I1, I2, I3]))
            return 2.0 * (d[0] * dI1 + d[1] * dI2 + d[2] * dI3)

        self._pk2 = pk2

        def step_one(C_prev, Uv, C, dt):
            invUv = jnp.linalg.inv(Uv)
            Ce0 = invUv @ C_prev @ invUv
            I1, I2, I3, dI1, dI2, dI3 = self.basic_invars(Ce0)
            d = self.grad_neq(jnp.stack([I1, I2, I3]))
            Sigma = 2.0 * Ce0 @ (d[0] * dI1 + d[1] * dI2 + d[2] * dI3)
            I1s, sq, cub, dI1s, dsq, dcub = self.mod_dev(Sigma)
            dg = self.grad_om(jnp.stack([I1s, sq, cub]))
            Dv = dg[0] * dI1s + dg[1] * dsq + dg[2] * dcub
            Cv = Uv @ self.expm(2.0 * dt * Dv) @ Uv
            I1v, J2v, J3v, dI1v, dJ2v, dJ3v = self.deviator_invars(Cv)
            dgv = jax.grad(self.gen_sqrt)(jnp.stack([I1v, J2v, J3v]))
            Uv_new = dgv[0] * dI1v + dgv[1] * dJ2v + dgv[2] * dJ3v
            invUv2 = jnp.linalg.inv(Uv_new)
            Ce = invUv2 @ C @ invUv2
            PK2 = invUv2 @ self._pk2(Ce, self.grad_neq) @ invUv2 + self._pk2(C, self.grad_eq)
            return PK2, Uv_new

        self._step_one = step_one
        self.step_batch = jax.jit(jax.vmap(step_one))

    # ------------------------------------------------------------------
    def bind_model(self, model, data) -> None:
        """绑定 MuJoCo flex 的顶点/单元/DOF。

        用 `data.flexvert_xpos` 作为顶点坐标（包含 pinned 顶点）；
        pinned 顶点的 bodyid=-1，不施加 qfrc，反力由约束承担。
        """
        self.model = model
        self.elem = np.asarray(model.flex_elem).reshape(-1, 4)
        self.bodyid = np.asarray(model.flex_vertbodyid)
        self.rest = np.asarray(data.flexvert_xpos).copy()
        self.dofadr = np.asarray(model.body_dofadr[self.bodyid])
        self.free = self.dofadr >= 0
        X = self.rest[self.elem]
        Dm = np.stack([X[:, 1] - X[:, 0], X[:, 2] - X[:, 0], X[:, 3] - X[:, 0]], axis=2)
        self.Dm_inv = np.linalg.inv(Dm)
        self.V0 = np.abs(np.linalg.det(Dm)) / 6.0
        self.state = FemState(
            C_prev=np.repeat(np.eye(3)[None, :, :], len(self.elem), axis=0),
            Uv=np.repeat(np.eye(3)[None, :, :], len(self.elem), axis=0),
        )

    def _kinematics(self, data):
        x = np.asarray(data.flexvert_xpos)[self.elem]
        Ds = np.stack([x[:, 1] - x[:, 0], x[:, 2] - x[:, 0], x[:, 3] - x[:, 0]], axis=2)
        F = Ds @ self.Dm_inv
        C = np.einsum("mji,mjk->mik", F, F)
        return x, F, C

    def nodal_forces(self, F, PK2):
        P = F @ PK2
        G = np.transpose(self.Dm_inv, (0, 2, 1))
        grads = np.concatenate(
            [-(G[:, 0] + G[:, 1] + G[:, 2])[:, None, :], G], axis=1
        )
        f = -self.V0[:, None, None] * np.einsum("mij,mkj->mki", P, grads)
        out = np.zeros((len(self.bodyid), 3))
        np.add.at(out, self.elem.reshape(-1), f.reshape(-1, 3))
        return out

    def forces_at(self, x: np.ndarray):
        """固定内部状态，仅计算给定 x 的 iCANN 节点力（准静态平衡用）。"""
        x = np.asarray(x)
        Ds = np.stack(
            [x[self.elem[:, 1]] - x[self.elem[:, 0]],
             x[self.elem[:, 2]] - x[self.elem[:, 0]],
             x[self.elem[:, 3]] - x[self.elem[:, 0]]],
            axis=2,
        )
        F = Ds @ self.Dm_inv
        C = np.einsum("mji,mjk->mik", F, F)
        PK2, _ = self.step_batch(
            self.jnp.asarray(self.state.C_prev),
            self.jnp.asarray(self.state.Uv),
            self.jnp.asarray(C),
            self.jnp.zeros((len(self.elem),)),
        )
        PK2 = np.asarray(PK2)
        return self.nodal_forces(F, PK2), PK2

    def step_positions(self, x: np.ndarray, dt: float, contact_f: np.ndarray | None = None):
        """给定 FEM 顶点 x，算 iCANN 节点力并推进内部状态。"""
        x = np.asarray(x)
        Ds = np.stack(
            [x[self.elem[:, 1]] - x[self.elem[:, 0]],
             x[self.elem[:, 2]] - x[self.elem[:, 0]],
             x[self.elem[:, 3]] - x[self.elem[:, 0]]],
            axis=2,
        )
        F = Ds @ self.Dm_inv
        C = np.einsum("mji,mjk->mik", F, F)
        PK2, Uv = self.step_batch(
            self.jnp.asarray(self.state.C_prev),
            self.jnp.asarray(self.state.Uv),
            self.jnp.asarray(C),
            self.jnp.full((len(self.elem),), float(dt)),
        )
        PK2 = np.asarray(PK2)
        self.state = FemState(C_prev=C, Uv=np.asarray(Uv))
        f = self.nodal_forces(F, PK2)
        if contact_f is not None:
            f = f + contact_f
        return f, PK2

    def apply(self, data) -> np.ndarray:
        """推进一个 MuJoCo 步的 iCANN 状态并写入 qfrc_applied；返回 PK2。"""
        x, F, C = self._kinematics(data)
        dt = float(self.model.opt.timestep)
        PK2, Uv = self.step_batch(
            self.jnp.asarray(self.state.C_prev),
            self.jnp.asarray(self.state.Uv),
            self.jnp.asarray(C),
            self.jnp.full((len(self.elem),), dt),
        )
        PK2 = np.asarray(PK2)
        self.state = FemState(C_prev=C, Uv=np.asarray(Uv))
        f = self.nodal_forces(F, PK2)
        free = self.free
        # 数值阻尼：抑制显式积分的高频振荡（仅标定场景）
        vel = np.asarray(data.qvel)[self.dofadr[free][:, None] + np.arange(3)[None, :]]
        f[free] -= 0.001 * vel
        data.qfrc_applied[:] = 0.0
        for k in range(3):
            data.qfrc_applied[self.dofadr[free] + k] += f[free, k]
        return PK2
