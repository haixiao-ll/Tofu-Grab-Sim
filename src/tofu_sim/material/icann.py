# -*- coding: utf-8 -*-
"""iCANN 前向的 NumPy 重实现（P1）。

只依赖 NumPy/SciPy，不依赖 JAX。实现的是论文 `iCANN_explicit.py` 的
`iCANNve_feature_explicit`：

    psi = sum( feature_psi * psi_terms(I1,I2,I3) )
    omega = sum( feature_omega * omega_terms(I1,sqrtJ2,cubicJ3) )
    Sigma = 2 C_e dpsi/dC_e
    Dv = d omega / d Sigma
    C_v = Uv exp(2 dt Dv) Uv
    Uv = sqrt(C_v)
    S = 2 Uv^-1 dpsi/dC_e Uv^-1

与原始代码的差异：
- 用 `scipy.linalg.expm` / 对称矩阵 `sqrtm` 替代 JAX 的 `expm` 和
  generating-function 级数；两者数学上等价，数值更直接。
- 对 psi/omega 的导数用中心差分；网络很小，149 步 × 108 条足够快。
  这是“前向重实现 + 数值校验”的第一版，后续可换解析导数。

符号约定（D2=B）：压缩为负。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.linalg import expm

from tofu_sim.material.weights import flatten_weights, load_jax_pickle

EPS = 1e-8
SQRT_EPS = 0.01
CUBIC_EPS = 0.01


# ---------------------------------------------------------------------------
# 基础张量工具（对应 helpers_material.py）
# ---------------------------------------------------------------------------
def nye2ten(vec: np.ndarray, fact: float = 2.0) -> np.ndarray:
    """Voigt/Nye 6 向量 -> 3x3 对称张量。"""
    v = np.asarray(vec, dtype=float)
    return np.array(
        [
            [v[0], v[3] / fact, v[4] / fact],
            [v[3] / fact, v[1], v[5] / fact],
            [v[4] / fact, v[5] / fact, v[2]],
        ]
    )


def ten2nye(A: np.ndarray, fact: float = 1.0) -> np.ndarray:
    """3x3 对称张量 -> Nye 6 向量。"""
    A = np.asarray(A, dtype=float)
    return np.array([A[0, 0], A[1, 1], A[2, 2], fact * A[0, 1], fact * A[0, 2], fact * A[1, 2]])


def deviator(A: np.ndarray) -> np.ndarray:
    return A - np.trace(A) / 3.0 * np.eye(3)


def sym(A: np.ndarray) -> np.ndarray:
    return 0.5 * (A + A.T)


def sym_sqrt(A: np.ndarray) -> np.ndarray:
    """对称半正定矩阵的平方根；负特征值截断到 1e-12。"""
    A = sym(A)
    w, V = np.linalg.eigh(A)
    w = np.clip(w, 1e-12, None)
    return V @ np.diag(np.sqrt(w)) @ V.T


def basic_invars(A: np.ndarray) -> tuple[float, float, float]:
    I1 = float(np.trace(A))
    I2 = float(0.5 * (I1**2 - np.trace(A @ A)))
    I3 = float(np.linalg.det(A))
    return I1, I2, I3


def isochoric_invars(I1: float, I2: float, I3: float) -> tuple[float, float]:
    return I1 / I3 ** (1.0 / 3.0), I2 / I3 ** (2.0 / 3.0)


def mod_square_root(x: float) -> float:
    return x / np.sqrt(x + SQRT_EPS)


def mod_cubic_root(x: float) -> float:
    return x / (abs(x) + CUBIC_EPS) ** (2.0 / 3.0)


def mod_deviator_invars(Sigma: np.ndarray) -> tuple[float, float, float]:
    """返回 I1, sqrtJ2, cubicJ3（对应 helpers_material.mod_deviator_invars）。"""
    dev = deviator(Sigma)
    J2 = float(0.5 * np.trace(dev @ dev))
    J3 = float(1.0 / 3.0 * np.trace(dev @ dev @ dev))
    return float(np.trace(Sigma)), mod_square_root(J2), mod_cubic_root(J3)


def num_grad(fun, x: np.ndarray, rel: float = 1e-5) -> np.ndarray:
    """中心差分梯度；x 为小向量（3维）。"""
    x = np.asarray(x, dtype=float)
    g = np.zeros_like(x)
    for i in range(x.size):
        h = rel * max(1.0, abs(float(x[i])))
        xp, xm = x.copy(), x.copy()
        xp[i] += h
        xm[i] -= h
        g[i] = (fun(xp) - fun(xm)) / (2.0 * h)
    return g


# ---------------------------------------------------------------------------
# 网络
# ---------------------------------------------------------------------------
def _feature_layer(inp: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    """feature 网络的一层：custom_max, linear, tanh, tanh^2。"""
    outs = []
    for j, act in enumerate(
        (
            lambda z: np.maximum(z, 0.0),
            lambda z: z,
            lambda z: np.tanh(z),
            lambda z: np.tanh(z) ** 2,
        )
    ):
        y = w[:, :, j] @ inp
        if j == 0:
            y = y + b[:, 0]
        outs.append(act(y))
    return np.concatenate(outs, axis=0)


class FeatureNet:
    """对应 AddOn_networks.feature；输出 = 1 + max(sum(...),0)。"""

    def __init__(self, params: dict[str, np.ndarray], n_layers: int = 3):
        self.p = params
        self.n_layers = n_layers

    def forward(self, x: np.ndarray) -> np.ndarray:
        inp = np.asarray(x, dtype=float).reshape(-1)
        for i in range(self.n_layers):
            inp = _feature_layer(
                inp,
                self.p[f"param_{i}_to_{i+1}"],
                self.p[f"bias_{i}_max"],
            )
        # 最后一层：custom_max + bias + 1
        y = self.p["param_sum"][:, :, 0] @ inp
        y = y + self.p["bias_sum"][:, 0]
        return np.maximum(y, 0.0) + 1.0


class PsiNet:
    """对应 energy.psi；返回 9 个势项（8 iso + 1 vol）。"""

    def __init__(self, params: dict[str, np.ndarray]):
        self.p = params

    def terms(self, invars: np.ndarray) -> np.ndarray:
        I1, I2, I3 = invars
        I1bar, I2bar = isochoric_invars(I1, I2, I3)
        x = np.array(
            [I1bar - 3.0, I2bar ** 1.5 - 3.0 ** 1.5],
            dtype=float,
        )
        base = np.concatenate((x, x**2), axis=0)  # 4
        exp_terms = np.exp(self.p["param_iso_1_exp"] * base) - 1.0  # 4
        iso = self.p["param_iso_2"] * np.concatenate((base, exp_terms), axis=0)  # 8
        vol = self.p["param_vol_2"] * (
            I3 ** self.p["param_vol_1"] - 1.0 - self.p["param_vol_1"] * np.log(I3)
        )
        return np.concatenate((iso, [vol]), axis=0)


class OmegaNet:
    """对应 potential.omega_nth；返回 8 个耗散势项。"""

    def __init__(self, params: dict[str, np.ndarray]):
        self.p = params

    @staticmethod
    def _abs_p(x: np.ndarray, p: float, eps: float = 1e-4) -> np.ndarray:
        u = x + np.sign(x) * eps
        return np.exp((1.0 + p) * np.log(np.abs(u) + eps))

    def terms(self, invars_stress: np.ndarray) -> np.ndarray:
        p = self.p
        # 第一层：3 个 abs^p 激活
        inp = np.asarray(invars_stress, dtype=float)
        first = []
        for j, power in enumerate(
            (p["power_abs1"], p["power_abs2"], p["power_abs3"])
        ):
            first.append(self._abs_p(p["param_0_to_1"][:, :, j] @ inp, float(power)))
        inp = np.concatenate(first, axis=0)  # 18

        # 第二层：custom_max + exp
        second = []
        for j, act in enumerate((lambda z: np.maximum(z, 0.0), lambda z: np.exp(z) - 1.0)):
            y = p["param_1_to_2"][:, :, j] @ inp
            if j == 0:
                y = y + p["bias_2_max"][:, 0]
            second.append(act(y))
        inp = np.concatenate(second, axis=0)  # 8

        # 第三层：custom_max + exp
        third = []
        for j, act in enumerate((lambda z: np.maximum(z, 0.0), lambda z: np.exp(z) - 1.0)):
            y = p["param_2_to_3"][:, :, j] @ inp
            if j == 0:
                y = y + p["bias_3_max"][:, 0]
            third.append(act(y))
        inp = np.concatenate(third, axis=0)  # 8

        return p["param_sum"] * np.maximum(inp, 0.0)


# ---------------------------------------------------------------------------
# 模型
# ---------------------------------------------------------------------------
@dataclass
class ICANNState:
    C_prev: np.ndarray = field(default_factory=lambda: np.eye(3))
    Uv: np.ndarray = field(default_factory=lambda: np.eye(3))


class ICANNModel:
    """单个豆腐模型的 iCANN 显式前向。"""

    def __init__(
        self,
        weight_path: str | Path,
        water: float,
        pk2_norm: float = 1.0,
        sigma_scale: float = 1.0,
    ):
        arrays = flatten_weights(load_jax_pickle(weight_path))
        prefix = "iCANN."
        self.psi_net = PsiNet(
            {
                k.removeprefix(prefix + "iCANNve_Psi."): v
                for k, v in arrays.items()
                if k.startswith(prefix + "iCANNve_Psi.")
            }
        )
        self.omega_net = OmegaNet(
            {
                k.removeprefix(prefix + "iCANNve_omega."): v
                for k, v in arrays.items()
                if k.startswith(prefix + "iCANNve_omega.")
            }
        )
        self.feature_psi = FeatureNet(
            {
                k.removeprefix(prefix + "iCANNve_feature_Psi."): v
                for k, v in arrays.items()
                if k.startswith(prefix + "iCANNve_feature_Psi.")
            }
        )
        self.feature_omega = FeatureNet(
            {
                k.removeprefix(prefix + "iCANNve_feature_omega."): v
                for k, v in arrays.items()
                if k.startswith(prefix + "iCANNve_feature_omega.")
            },
            n_layers=3,
        )
        # 平衡支：CANN_Psi + CANN_feature（BaseModel.forward 是两支相加）
        self.eq_psi_net = PsiNet(
            {
                k.removeprefix("CANN.CANN_Psi."): v
                for k, v in arrays.items()
                if k.startswith("CANN.CANN_Psi.")
            }
        )
        self.eq_feature = FeatureNet(
            {
                k.removeprefix("CANN.CANN_feature."): v
                for k, v in arrays.items()
                if k.startswith("CANN.CANN_feature.")
            }
        )
        self.water = float(water)
        # 训练时应力按 PK2_norm 归一化；模型输出乘回物理量
        self.pk2_norm = float(pk2_norm)
        # omega 的输入是 Mandel 应力；训练时若应力归一化，这里要乘回
        self.sigma_scale = float(sigma_scale)
        self.feature = np.array([self.water], dtype=float)
        self.w_psi = self.feature_psi.forward(self.feature)  # (9,)
        self.w_omega = self.feature_omega.forward(self.feature)  # (8,)
        self.w_eq = self.eq_feature.forward(self.feature)  # (9,)

    # -- 势与导数 ---------------------------------------------------------
    def psi_terms(self, invars: np.ndarray) -> np.ndarray:
        return self.psi_net.terms(invars)

    def psi(self, invars: np.ndarray) -> float:
        return float(np.dot(self.w_psi, self.psi_terms(invars)))

    def omega_terms(self, invars_stress: np.ndarray) -> np.ndarray:
        return self.omega_net.terms(invars_stress)

    def omega(self, invars_stress: np.ndarray) -> float:
        return float(np.dot(self.w_omega, self.omega_terms(invars_stress)))

    def eq_psi(self, invars: np.ndarray) -> float:
        return float(np.dot(self.w_eq, self.eq_psi_net.terms(invars)))

    def dpsi_eq_dinvars(self, invars: np.ndarray) -> np.ndarray:
        return num_grad(self.eq_psi, invars)

    def eq_stress(self, C: np.ndarray) -> np.ndarray:
        """平衡支 PK2 = 2 dpsi_eq/dC。"""
        C = sym(C)
        invars = np.array(basic_invars(C))
        dpsi = self.dpsi_eq_dinvars(invars)
        I1, _, I3 = invars
        dpsi_dC = (
            dpsi[0] * np.eye(3)
            + dpsi[1] * (I1 * np.eye(3) - C)
            + dpsi[2] * I3 * np.linalg.inv(C)
        )
        return 2.0 * dpsi_dC

    def dpsi_dinvars(self, invars: np.ndarray) -> np.ndarray:
        return num_grad(self.psi, invars)

    def domega_dinvars(self, invars_stress: np.ndarray) -> np.ndarray:
        return num_grad(self.omega, invars_stress)

    # -- 应力/演化 --------------------------------------------------------
    def _stress_from_Ce(self, Ce: np.ndarray) -> np.ndarray:
        invars = np.array(basic_invars(Ce))
        dpsi = self.dpsi_dinvars(invars)
        I1, _, I3 = invars
        invC = np.linalg.inv(Ce)
        dpsi_dC = (
            dpsi[0] * np.eye(3)
            + dpsi[1] * (I1 * np.eye(3) - Ce)
            + dpsi[2] * I3 * invC
        )
        return 2.0 * dpsi_dC

    def step(self, C: np.ndarray, dt: float, state: ICANNState) -> tuple[np.ndarray, ICANNState]:
        """推进一个时间步；返回压缩为负的 PK2（6 向量）与新状态。"""
        C = sym(np.asarray(C, dtype=float))
        invUv0 = np.linalg.inv(state.Uv)
        Ce0 = invUv0 @ state.C_prev @ invUv0
        Sigma = self._stress_from_Ce(Ce0) * self.sigma_scale  # 2 Ce dpsi/dCe

        I1s, sqrtJ2s, cubicJ3s = mod_deviator_invars(Sigma)
        dg = self.domega_dinvars(np.array([I1s, sqrtJ2s, cubicJ3s]))

        # d sqrtJ2 / dJ2 和 d cubicJ3 / dJ3（小量，中心差分）
        J2 = 0.5 * np.trace(deviator(Sigma) @ deviator(Sigma))
        J3 = 1.0 / 3.0 * np.trace(deviator(Sigma) @ deviator(Sigma) @ deviator(Sigma))
        dsq = (mod_square_root(J2 + 1e-6) - mod_square_root(J2 - 1e-6)) / 2e-6
        dcu = (mod_cubic_root(J3 + 1e-6) - mod_cubic_root(J3 - 1e-6)) / 2e-6
        dev = deviator(Sigma)
        Dv = (
            dg[0] * np.eye(3)
            + dg[1] * dsq * dev
            + dg[2] * dcu * deviator(dev @ dev)
        )
        Cv = state.Uv @ expm(2.0 * dt * Dv) @ state.Uv
        Uv = sym_sqrt(Cv)
        invUv = np.linalg.inv(Uv)
        Ce = invUv @ C @ invUv
        # _stress_from_Ce 已含 2*dpsi/dCe；这里只做拉回
        PK2_neq = invUv @ self._stress_from_Ce(Ce) @ invUv
        PK2 = self.eq_stress(C) + PK2_neq
        return ten2nye(PK2 * self.pk2_norm, 1.0), ICANNState(C_prev=C, Uv=Uv)
