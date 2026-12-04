# iCANN-FEM × MuJoCo（P1 压缩）

> 目标：不用 MuJoCo 原生 SVK，而是把论文 iCANN 本构逐 tet 接入 MuJoCo。
>
> 当前状态：30% 接触压缩路径已跑通；`C11=C22≈1`、`C33≈0.49`、顶部穿透 ≈1e-12 m。

## 1. 为什么不用 SVK

SVK 是 MuJoCo flex 自带超弹性，不是论文模型。论文是：

- `F = F_e · F_i`；
- `ψ = ψ_eq(C) + ψ_neq(C_e)`；
- 耗散势 `φ(Σ)` 驱动 `F_i`；
- 水含量特征网络。

SVK 没有内部变量/率相关/水含量，只能做“等效刚度”基线，不能称为 iCANN 复刻。

## 2. 可批量 iCANN 本构核

代码：[`src/tofu_sim/sim/icann_fem.py`](../src/tofu_sim/sim/icann_fem.py)

- 直接 import 论文 `model_training` 的 `psi` / `omega_nth` / `feature` 网络；
- 复刻 `iCANNve_feature_explicit.forward` 的显式更新：
  - `Ce0`、`Sigma`、`Dv`、`Cv = Uv exp(2dt Dv) Uv`；
  - `Uv = ∂G/∂invars(Cv)`（论文 generating function）；
  - `PK2_eq + PK2_neq`；
- `jax.vmap` 批量到全部 tets；
- 与论文原版单步对比：silken 前 9 步 **max diff = 0.0**。

## 3. 与 MuJoCo 的耦合

- MuJoCo flex 作为**运动学碰撞代理/视觉网格**；
- 每个增量先把 FEM 顶点写进 flex `qpos`；
- `mj_forward` 计算压头/腔体/底面接触；
- 接触力回传 iCANN-FEM，推进内部状态和顶点；
- 顶板/腔体/底面仍由 MuJoCo 刚体负责，可用内置 viewer 查看。

## 4. 30% 结果

命令：

```bash
python scripts/contact30_path.py --tofu silken --strain 0.30 --inc 30 --iters 20 --render-dir artifacts/render/final
```

<table align="center">
<thead>
<tr>
<th align="center">tofu</th>
<th align="center">C11/C22</th>
<th align="center">C33</th>
<th align="center">S33</th>
<th align="center">ncon</th>
<th align="center">top penetration</th>
</tr>
</thead>
<tbody>
<tr>
<td align="center">silken</td>
<td align="center">1.000000</td>
<td align="center">0.4900</td>
<td align="center">-3.76 kPa</td>
<td align="center">245</td>
<td align="center">5.7e-12 m</td>
</tr>
<tr>
<td align="center">firm</td>
<td align="center">1.000000</td>
<td align="center">0.4900</td>
<td align="center">-25.53 kPa</td>
<td align="center">245</td>
<td align="center">5.7e-12 m</td>
</tr>
<tr>
<td align="center">extrafirm</td>
<td align="center">1.000000</td>
<td align="center">0.4900</td>
<td align="center">-31.15 kPa</td>
<td align="center">245</td>
<td align="center">5.7e-12 m</td>
</tr>
</tbody>
</table>

- 没有整体平移；
- 30% 压缩可见；
- 30 个增量全部 finite；
- 渲染输出：`artifacts/render/final/`（`compression.gif`、`before_after.png`、`frame_*.png`）。

## 5. 关键修复

1. 顶层 tet 局部反转：用**仿射初值 + 接触平衡**逐步推进，而不是从 affine 直接当结果；
2. 原始 `model_training` 模块 import 时会 `os.chdir`：在 `_import_original` 中保存/恢复 cwd，避免把日志/渲染写进 `data/`；
3. 顶层穿透检查：`flex_zmax - (mocap_z - 0.5 mm)`，30% 时约 `6.7e-12 m`；
4. 视觉：豆腐材质 `1.0 0.93 0.78`、双方向光、腔体透明度 0.02。

## 6. 限制

- 这是**准静态接触平衡**，不是显式 `mj_step` 动力积分；
- 仿射初值只用于稳定路径，最终状态由接触残差决定；
- 30% 的 `S33` 尚未和 JAX 同速率参考做定量对齐；
- 渲染仍是 MuJoCo 原生低多边形网格，不是 3DGS/Blender 级外观。


## 7. 三豆腐与 PBR/应力渲染

- MuJoCo 原生 viewer：`--viewer`，碰撞腔壁视觉隐藏（`--show-chamber` 才显示），豆腐三色（silken 浅奶油 / firm 米黄 / extrafirm 深米色）。
- PyVista PBR/SSAO 离屏：`scripts/render_pbr_stress.py`，读 `trajectory.npz`，逐顶点 `S33 (kPa)`。
- 输出：
  - `artifacts/render/pbr_{silken,firm,extrafirm}/combined_030.png`
  - `combined.gif`、`comparison.png`
  - `artifacts/render/pbr_three_tofu.png`

注意：约束压缩是均匀场，所以 S33 云图在豆腐表面接近单一颜色；colorbar 表示压缩幅值，不是数值错误。
