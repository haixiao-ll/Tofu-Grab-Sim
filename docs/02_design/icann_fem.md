# iCANN-FEM × MuJoCo（A 路线）

> 目标：不用 MuJoCo 原生 SVK 弹性，而是把论文 iCANN 本构逐 tet 注入 MuJoCo。
>
> 当前状态：**本构核已与论文原版逐步对齐（diff=0）；MuJoCo 接触/运动耦合仍在调试。**

## 1. 为什么不用 SVK

SVK 是 MuJoCo flex 自带超弹性，不是论文模型。论文是：

- `F = F_e · F_i`；
- `ψ = ψ_eq(C) + ψ_neq(C_e)`；
- 耗散势 `φ(Σ)` 驱动 `F_i`；
- 水含量特征网络。

SVK 没有内部变量/率相关/水含量，只能做“等效刚度”基线，不能称为 iCANN 复刻。

## 2. 已实现：可批量 iCANN 本构核

代码：[`src/tofu_sim/sim/icann_fem.py`](../src/tofu_sim/sim/icann_fem.py)

- 直接 import 论文 `model_training` 的 `psi` / `omega_nth` / `feature` 网络；
- 复刻 `iCANNve_feature_explicit.forward` 的显式更新：
  - `Ce0`、`Sigma`、`Dv`、`Cv = Uv exp(2dt Dv) Uv`；
  - `Uv = ∂G/∂invars(Cv)`（论文 generating function）；
  - `PK2_eq + PK2_neq`；
- `jax.vmap` 批量到 1628 tets；
- 与论文原版单步对比：silken 前 9 步 **max diff = 0.0**。

## 3. 已实现：节点力组装

- `P = F · PK2`；
- `f_i = -V0 P ∇N_i`；
- 汇总到 flex 顶点，写入 `data.qfrc_applied`；
- MuJoCo 负责网格、约束腔、mocap 压头、接触。

## 4. 当前阻塞

MuJoCo 探针（[`scripts/mujoco_icann_fem_probe.py`](../scripts/mujoco_icann_fem_probe.py)）能编译、能施加 `qfrc_applied`，但：

- 压头下压 0.2 mm 后，`C` 仍为 `diag(1,1,1)`，试样没有真正变形；
- 接触力只有 ~2e-4 N，`qacc` 很小；
- 说明 mocap 压头/接触没有把位移传进 flex 顶点，或 flex 顶点被约束/求解器冻结。

这不是本构核的问题（核已精确），而是 **MuJoCo flex 的接触/自由度耦合**还没打通。

## 5. 下一步

1. 用单 tet / 单轴位移直接设 `qpos`，确认 flex DOF 能自由运动；
2. 检查 mocap 压头是否真正接触（`contact.dist`、`geom` 对）；
3. 修接触 `solref/solimp` 与顶点质量；
4. 单 tet 压缩 → 96 tets → 1628 tets，与 JAX 参考对比；
5. 再做三类豆腐标定。

## 6. 复现

```bash
# 本构核单元验证（需要 JAX 0.4.31）
python scripts/mujoco_icann_fem_probe.py --tofu silken --press 0.0002 --steps 500
```

> 注意：该探针目前只验证耦合路径，不作为定量结果。


## 7. 混合架构已跑通（小变形）

`scripts/hybrid_compression.py` 用 MuJoCo flex 作为**运动学碰撞代理/视觉网格**：

- 每步把 FEM 顶点写进 flex qpos；
- MuJoCo `mj_step` 计算压头/腔体/底面接触；
- 接触力回传 FEM，iCANN 推进内部状态和顶点；
- 机械臂/压头仍由 MuJoCo 刚体负责，可用内置 viewer 查看。

2% 压缩（silken，press=0.2 mm，1000 步）：

```text
C mean = [1.00003, 1.00003, 0.98052]
S33 = -0.0778 kPa
```

试样是**轴向压缩、侧向≈1**，不再是整体平移；说明接触链和 iCANN-FEM 已经耦合起来。

运行：

```bash
python scripts/hybrid_compression.py --tofu silken --steps 1000 --press 0.0002 --viewer
```

限制：5% 以上会过冲/NaN，需要子步/阻尼/接触参数继续标定；P1 尚未完成。
