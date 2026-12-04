# iCANN 权重清单

> 由 `scripts/extract_weights.py` 自动生成。JAX pickle 通过自定义 Unpickler
> 还原为 numpy；未安装 JAX。`*_1`/`*_2` 等后缀暂按“独立训练 run”处理，
> 是否为最终模型需在 P1 与论文系数/曲线核对后再定。

生成时间（UTC）：2026-11-27T08:52:41.649429+00:00

| tofu | run | arrays | npz |
|:---:|:---:|:---:|:---:|
| extrafirm | extrafirm_1 | 42 | `artifacts/p0/weights/extrafirm__extrafirm_1.npz` |
| extrafirm | extrafirm_2 | 42 | `artifacts/p0/weights/extrafirm__extrafirm_2.npz` |
| firm | firm_1 | 42 | `artifacts/p0/weights/firm__firm_1.npz` |
| firm | firm_2 | 42 | `artifacts/p0/weights/firm__firm_2.npz` |
| firm | firm_3 | 42 | `artifacts/p0/weights/firm__firm_3.npz` |
| silken | silken_1 | 42 | `artifacts/p0/weights/silken__silken_1.npz` |
| silken | silken_2 | 42 | `artifacts/p0/weights/silken__silken_2.npz` |

## 标量参数（节选）

完整标量见 `artifacts/p0/weights/weights_summary.json`。

| tofu/run | 关键标量 | 值 |
|:---:|:---:|:---:|
| extrafirm/extrafirm_1 | `CANN.CANN_Psi.param_vol_1` | 1.89668 |
| extrafirm/extrafirm_1 | `CANN.CANN_Psi.param_vol_2` | 0 |
| extrafirm/extrafirm_1 | `iCANN.iCANNve_Psi.param_vol_1` | 1.40133 |
| extrafirm/extrafirm_1 | `iCANN.iCANNve_Psi.param_vol_2` | 0 |
| extrafirm/extrafirm_2 | `CANN.CANN_Psi.param_vol_1` | 4.91999 |
| extrafirm/extrafirm_2 | `CANN.CANN_Psi.param_vol_2` | 0.00151447 |
| extrafirm/extrafirm_2 | `iCANN.iCANNve_Psi.param_vol_1` | 1.39357 |
| extrafirm/extrafirm_2 | `iCANN.iCANNve_Psi.param_vol_2` | 0 |
| firm/firm_1 | `CANN.CANN_Psi.param_vol_1` | 1.89726 |
| firm/firm_1 | `CANN.CANN_Psi.param_vol_2` | 0 |
| firm/firm_1 | `iCANN.iCANNve_Psi.param_vol_1` | 1.37778 |
| firm/firm_1 | `iCANN.iCANNve_Psi.param_vol_2` | 0 |
| firm/firm_2 | `CANN.CANN_Psi.param_vol_1` | 2.03915 |
| firm/firm_2 | `CANN.CANN_Psi.param_vol_2` | 0 |
| firm/firm_2 | `iCANN.iCANNve_Psi.param_vol_1` | 2.026 |
| firm/firm_2 | `iCANN.iCANNve_Psi.param_vol_2` | 0.00868993 |
| firm/firm_3 | `CANN.CANN_Psi.param_vol_1` | 1.38809 |
| firm/firm_3 | `CANN.CANN_Psi.param_vol_2` | 0 |
| firm/firm_3 | `iCANN.iCANNve_Psi.param_vol_1` | 1.4392 |
| firm/firm_3 | `iCANN.iCANNve_Psi.param_vol_2` | 0.0181262 |
| silken/silken_1 | `CANN.CANN_Psi.param_vol_1` | 1.82729 |
| silken/silken_1 | `CANN.CANN_Psi.param_vol_2` | 0 |
| silken/silken_1 | `iCANN.iCANNve_Psi.param_vol_1` | 0.57882 |
| silken/silken_1 | `iCANN.iCANNve_Psi.param_vol_2` | 0.0313496 |
| silken/silken_2 | `CANN.CANN_Psi.param_vol_1` | 5.50729 |
| silken/silken_2 | `CANN.CANN_Psi.param_vol_2` | 0.00442423 |
| silken/silken_2 | `iCANN.iCANNve_Psi.param_vol_1` | 0.546386 |
| silken/silken_2 | `iCANN.iCANNve_Psi.param_vol_2` | 0 |

## 下一步（P1）

1. 对照 `model_training/potential.py`、`energy.py`、`AddOn_networks.py` 还原前向；
2. 用论文报告的系数/曲线核对每个 run，确定最终模型；
3. 数值切线用有限差分校验，再进入 MuJoCo 标定。
