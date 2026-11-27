# iCANN 前向重实现（P1-WIP）

> 目的：在不安装 JAX 的前提下，用 NumPy/SciPy 复刻论文的
> `iCANNve_feature_explicit_solid`，并用 `prediction_data` 做数值校验。
>
> 结论先行：**网络结构/演化已跑通，但 pkl 权重与论文系数之间存在 per-tofu
> 归一化因子，论文代码没有显式导出。严格 3D 复刻需要继续逆向训练/归一化流程。**

## 1. 已实现

代码：[`src/tofu_sim/material/icann.py`](../src/tofu_sim/material/icann.py)

- `FeatureNet`：对应 `AddOn_networks.feature`（4 种激活 + 正层 + 1）。
- `PsiNet`：对应 `energy.psi`（8 个 iso 项 + 1 个 vol 项）。
- `OmegaNet`：对应 `potential.omega_nth`（3 层、abs^p / max / exp）。
- `ICANNModel`：
  - 平衡支 `CANN_Psi + CANN_feature`；
  - 非平衡支 `iCANNve_Psi + iCANNve_feature_Psi`；
  - 耗散势 `iCANNve_omega + iCANNve_feature_omega`；
  - 显式更新 `C_v = Uv exp(2 dt Dv) Uv`，`Uv = sqrt(C_v)`；
  - 总应力 = 平衡支 + 非平衡支（对应 `BaseModel.forward` 的求和）。
- 用 `scipy.linalg.expm` + 对称 `sqrtm` 替代 JAX generating function 级数；
  对 ψ/ω 的导数用中心差分（网络小，149 步×108 条足够快）。

## 2. 校验结果（silken_2，`prediction_data` rate40_1）

| 项目 | 结果 |
|---|---|
| 参考 S RMS | 0.584 kPa |
| 原始 pkl 权重前向 RMSE | 0.417 kPa（相对 71%） |
| 原始 pkl 轴向峰值（i=74） | -0.82 kPa vs ref -2.09 kPa（约 2.5× 低） |
| 原始 pkl 小应变（i=1） | -0.0085 vs ref -0.0503（约 6× 低） |

论文系数直接代入（silken eq：0.158 / 0.052 / 5.507）时：

- i=1 轴向：-0.0427 vs ref -0.0503（接近）；
- 但侧向：-0.042 vs ref -0.007（明显偏大），说明 **C/S 的约定或侧向边界还不是简单的“总 C + 总 S”**。

## 3. 发现：per-tofu 归一化因子

把论文报告的系数与 pkl 权重逐项对比，得到近似比例：

| tofu | pkl → 论文 scale | 证据 |
|---|---:|---|
| silken | ~11.8 | iso 0.01336→0.158；vol 0.00442→0.052；neq 0.0996→1.179 |
| firm | ~95.8 | iso 0.00142→0.136；quad I1 0.05488→5.250；neq 0.05003→4.952 |
| extrafirm | ~135.8 | iso 0.00111→0.151；neq 0.06007→8.160；neq quad 0.02013→2.735 |

- 这不是 `FeatureNet` 的输出：`dict_addon_0` 把 `feature.param_sum` 固定为 0，
  网络输出 = 1；所以 scale 不在 feature 网络里。
- 训练代码里也没有显式的 `stress_scale`/归一化；可能是数据预处理或后处理阶段
  对每条曲线做了归一化，但没有随 pkl 导出。
- `prediction_data` 的 C 列是否就是总 C、S 列是否就是总 PK2，也需要进一步核对；
  当前侧向应力对不上，说明至少有一处约定不同。

## 4. 两条路线

### A. 继续追求完整 3D iCANN 复刻（研究型）

- 继续逆向 `feature_training_data.py` / `execute_training.py` 的归一化与数据管线；
- 核对 prediction_data 的 C/S 定义、侧向边界、时间步（0.049 vs 0.002）；
- 目标是逐点复现 108 条 prediction_data，误差 <1%。
- 代价：可能几天，且对 MuJoCo 抓取不是必需。

### B. 用 paper108 实测 + prediction_data 做 1D 等效粘弹模型（推荐）

- 只保留轴向 `S(λ, rate)`；用 paper108 的实测曲线做主拟合，prediction_data 做平滑先验；
- 形式：`S = S_eq(λ) + Σ q_i`，`dq_i/dt = (S_neq_i(λ) - q_i)/τ_i`；
- 直接映射到 MuJoCo flex 的 `young/poisson/damping` + 外部 Prony；
- 代价：1–2 天；足够支撑 P2 夹取标定。
- 风险：放弃 3D 全 iCANN；但方块/夹持本来就要用 V1 参考，不影响项目主线。

## 5. 推荐

**P1 走 B**：先把 MuJoCo 的豆腐材料标定跑通；完整 3D iCANN 作为 P4 的 V1 参考/后续工作。
如果你更看重“严格复刻论文模型”，再走 A。

## 6. 复现

```bash
python scripts/verify_icann.py --model silken \
  --file data/extracted/prediction_data/individual_model/tofu_silken/train/rate40/conf-compr_silken_train_40pc_1.txt
```

输出 RMSE、相对误差和前几个时间点的 ref/pred。
