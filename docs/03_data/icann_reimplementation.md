# 完整 3D iCANN 复刻（JAX 真值 / NumPy 探索）

> 目标：用论文原始模型逐点复现 `prediction_data`，再作为 MuJoCo/方块/夹持的参考。
>
> 结论：**JAX 原版已跑通；silken、firm 逐点精确复现，extrafirm 仍有系统性偏差（约 27%），
> 需要继续按项排查。** 这是数据/模型项的问题，不是平台问题。

## 1. 关键修正

### 1.1 第一列是 dt，不是累计时间

`loadings/*.txt` 与 `prediction_data/*.txt` 的第一列是**每步时间增量**（0, 0.049152, 0.049152, …），
不是累计时间。之前用 `t[i]-t[i-1]` 导致大部分步 `dt=0`、`Uv` 不更新，模型退化成纯弹性。
改为直接读第一列后，JAX 原版与 NumPy 版都恢复演化。

### 1.2 训练应力有 per-tofu 归一化 `PK2_norm`

`prediction_data` 的预测列 = **原始 JAX 输出 × PK2_norm**。逐点反推：

<table align="center">
<thead>
<tr>
<th align="center">tofu</th>
<th align="center"><code>PK2_norm</code></th>
<th align="center">备注</th>
</tr>
</thead>
<tbody>
<tr>
<td align="center">silken</td>
<td align="center">5.9191</td>
<td align="center">与 <code>prediction_data</code> 逐点一致</td>
</tr>
<tr>
<td align="center">firm</td>
<td align="center">67.9279</td>
<td align="center">与 <code>prediction_data</code> 逐点一致</td>
</tr>
<tr>
<td align="center">extrafirm</td>
<td align="center">67.9279</td>
<td align="center">小应变偏高约 5.7%，全曲线 RMSE 1.24 kPa</td>
</tr>
</tbody>
</table>

`execute_model_jit_all.py` 里的 `PK2_norm_val = [5.9191, 47.8348, 67.9279]` 注释顺序不可靠；
上表是按逐点复现反推的经验值。

## 2. JAX 原版验证

脚本：[`scripts/verify_icann_jax.py`](../scripts/verify_icann_jax.py)

直接 import 论文的 `iCANNve_feature_explicit_solid`，加载 pkl，逐步 forward，再乘 `PK2_norm`。

全 paper108 扫描（`scripts/validate_icann_jax_all.py`，结果见
[icann_jax_validation.md](icann_jax_validation.md)）：

<table align="center">
<thead>
<tr>
<th align="center">tofu</th>
<th align="center">n</th>
<th align="center">median R²</th>
<th align="center">trimmed mean R²</th>
<th align="center">R²&gt;0.9</th>
<th align="center">median RMSE (kPa)</th>
</tr>
</thead>
<tbody>
<tr>
<td align="center">silken</td>
<td align="center">34</td>
<td align="center"><strong>0.99999999998</strong></td>
<td align="center">0.99999999997</td>
<td align="center"><strong>32/34</strong></td>
<td align="center">2.1e-6</td>
</tr>
<tr>
<td align="center">firm</td>
<td align="center">33</td>
<td align="center"><strong>0.99999999988</strong></td>
<td align="center">0.99999982</td>
<td align="center"><strong>32/33</strong></td>
<td align="center">4.8e-5</td>
</tr>
<tr>
<td align="center">extrafirm</td>
<td align="center">33</td>
<td align="center">0.8433</td>
<td align="center">0.8561</td>
<td align="center">16/33</td>
<td align="center">1.407</td>
</tr>
</tbody>
</table>

说明：

- `prediction_data` 只有 100/108 条（8 条 test 缺失），所以 n=34/33/33；缺失的 8 条后续用实验曲线补。
- silken/firm 绝大多数曲线逐点精确；极少数低应力曲线 R² 为负（参考方差太小/数据异常），中位数才是可靠指标。
- extrafirm 仍是系统偏差，不能算复刻完成。

extrafirm 细节：

- i=1：pred `-0.5302` vs ref `-0.5015`（轴向 +5.7%）；侧向 `0.0668` vs `0.0278`（2.4×）。
- 最优整体 scale = 61.20，RMSE 仍 1.14 kPa → **不是单一 scale 问题**。
- 怀疑项：`CANN_Psi.param_vol_2` 的 1/2 因子、`param_iso_1_exp` 的 exp 项、或 `CANN_feature` 的
  特征值约定。需要用 JAX 逐项消融（置零/减半）定位。

## 3. NumPy 重实现的状态

[`src/tofu_sim/material/icann.py`](../src/tofu_sim/material/icann.py) 已能跑，但：

- 用 `sqrtm` 替代论文的 generating-function 级数，用有限差分替代 JAX autograd；
- silken 全曲线 S11 仍有约 10–30% 偏差（i1 精确，i74 偏低）。

**结论：NumPy 版暂时只作探索，不作为论文级真值；P1 以 JAX 原版为准。**
如果最终要在无 JAX 环境部署，再按 generating function 逐行移植。

## 4. 下一步

1. **extrafirm 逐项消融**：在 JAX 里分别改 `param_vol_2`（×0.5/×1）、`param_iso_1_exp`（置零）、
   `feature`（置 1/用 0.86），看 i1/i74/侧向是否对齐。
2. **全 108 条验证**：用 `lax.scan` + `jax.jit` 跑完 paper108，输出 R²/RMSE/峰值误差；目标 <1%。
3. **固化参考数据**：为每条 paper108 生成 `S(t)` 参考，存入 `artifacts/p1/icann_jax/`。
4. **接 MuJoCo**：用 JAX 参考生成方块/夹持边界条件下的应力，作为 V1 参考；MuJoCo flex 只做等效标定。

## 5. 复现

```bash
# silken（已精确）
python scripts/verify_icann_jax.py --model silken --steps 149 \
  --file data/extracted/prediction_data/individual_model/tofu_silken/train/rate40/conf-compr_silken_train_40pc_1.txt

# firm（已精确）
python scripts/verify_icann_jax.py --model firm --steps 149 \
  --file data/extracted/prediction_data/individual_model/tofu_firm/train/rate40/conf-compr_firm_train_40pc_1.txt

# extrafirm（WIP）
python scripts/verify_icann_jax.py --model extrafirm --steps 149 \
  --file data/extracted/prediction_data/individual_model/tofu_extrafirm/train/rate40/conf-compr_extrafirm_train_40pc_1.txt
```

> 依赖：`jax==0.4.31`、`jaxlib==0.4.31`（Windows cp312 有 CPU wheel）。
