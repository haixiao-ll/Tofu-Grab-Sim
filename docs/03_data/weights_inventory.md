# iCANN 权重清单

> 由 `scripts/extract_weights.py` 自动生成。JAX pickle 通过自定义 Unpickler
> 还原为 numpy；未安装 JAX。`*_1`/`*_2` 等后缀暂按“独立训练 run”处理，
> 是否为最终模型需在 P1 与论文系数/曲线核对后再定。

生成时间（UTC）：2026-11-27T08:52:41.649429+00:00

<table align="center">
<thead>
<tr>
<th align="center">tofu</th>
<th align="center">run</th>
<th align="center">arrays</th>
<th align="center">npz</th>
</tr>
</thead>
<tbody>
<tr>
<td align="center">extrafirm</td>
<td align="center">extrafirm_1</td>
<td align="center">42</td>
<td align="center"><code>artifacts/p0/weights/extrafirm__extrafirm_1.npz</code></td>
</tr>
<tr>
<td align="center">extrafirm</td>
<td align="center">extrafirm_2</td>
<td align="center">42</td>
<td align="center"><code>artifacts/p0/weights/extrafirm__extrafirm_2.npz</code></td>
</tr>
<tr>
<td align="center">firm</td>
<td align="center">firm_1</td>
<td align="center">42</td>
<td align="center"><code>artifacts/p0/weights/firm__firm_1.npz</code></td>
</tr>
<tr>
<td align="center">firm</td>
<td align="center">firm_2</td>
<td align="center">42</td>
<td align="center"><code>artifacts/p0/weights/firm__firm_2.npz</code></td>
</tr>
<tr>
<td align="center">firm</td>
<td align="center">firm_3</td>
<td align="center">42</td>
<td align="center"><code>artifacts/p0/weights/firm__firm_3.npz</code></td>
</tr>
<tr>
<td align="center">silken</td>
<td align="center">silken_1</td>
<td align="center">42</td>
<td align="center"><code>artifacts/p0/weights/silken__silken_1.npz</code></td>
</tr>
<tr>
<td align="center">silken</td>
<td align="center">silken_2</td>
<td align="center">42</td>
<td align="center"><code>artifacts/p0/weights/silken__silken_2.npz</code></td>
</tr>
</tbody>
</table>

## 标量参数（节选）

完整标量见 `artifacts/p0/weights/weights_summary.json`。

<table align="center">
<thead>
<tr>
<th align="center">tofu/run</th>
<th align="center">关键标量</th>
<th align="center">值</th>
</tr>
</thead>
<tbody>
<tr>
<td align="center">extrafirm/extrafirm_1</td>
<td align="center"><code>CANN.CANN_Psi.param_vol_1</code></td>
<td align="center">1.89668</td>
</tr>
<tr>
<td align="center">extrafirm/extrafirm_1</td>
<td align="center"><code>CANN.CANN_Psi.param_vol_2</code></td>
<td align="center">0</td>
</tr>
<tr>
<td align="center">extrafirm/extrafirm_1</td>
<td align="center"><code>iCANN.iCANNve_Psi.param_vol_1</code></td>
<td align="center">1.40133</td>
</tr>
<tr>
<td align="center">extrafirm/extrafirm_1</td>
<td align="center"><code>iCANN.iCANNve_Psi.param_vol_2</code></td>
<td align="center">0</td>
</tr>
<tr>
<td align="center">extrafirm/extrafirm_2</td>
<td align="center"><code>CANN.CANN_Psi.param_vol_1</code></td>
<td align="center">4.91999</td>
</tr>
<tr>
<td align="center">extrafirm/extrafirm_2</td>
<td align="center"><code>CANN.CANN_Psi.param_vol_2</code></td>
<td align="center">0.00151447</td>
</tr>
<tr>
<td align="center">extrafirm/extrafirm_2</td>
<td align="center"><code>iCANN.iCANNve_Psi.param_vol_1</code></td>
<td align="center">1.39357</td>
</tr>
<tr>
<td align="center">extrafirm/extrafirm_2</td>
<td align="center"><code>iCANN.iCANNve_Psi.param_vol_2</code></td>
<td align="center">0</td>
</tr>
<tr>
<td align="center">firm/firm_1</td>
<td align="center"><code>CANN.CANN_Psi.param_vol_1</code></td>
<td align="center">1.89726</td>
</tr>
<tr>
<td align="center">firm/firm_1</td>
<td align="center"><code>CANN.CANN_Psi.param_vol_2</code></td>
<td align="center">0</td>
</tr>
<tr>
<td align="center">firm/firm_1</td>
<td align="center"><code>iCANN.iCANNve_Psi.param_vol_1</code></td>
<td align="center">1.37778</td>
</tr>
<tr>
<td align="center">firm/firm_1</td>
<td align="center"><code>iCANN.iCANNve_Psi.param_vol_2</code></td>
<td align="center">0</td>
</tr>
<tr>
<td align="center">firm/firm_2</td>
<td align="center"><code>CANN.CANN_Psi.param_vol_1</code></td>
<td align="center">2.03915</td>
</tr>
<tr>
<td align="center">firm/firm_2</td>
<td align="center"><code>CANN.CANN_Psi.param_vol_2</code></td>
<td align="center">0</td>
</tr>
<tr>
<td align="center">firm/firm_2</td>
<td align="center"><code>iCANN.iCANNve_Psi.param_vol_1</code></td>
<td align="center">2.026</td>
</tr>
<tr>
<td align="center">firm/firm_2</td>
<td align="center"><code>iCANN.iCANNve_Psi.param_vol_2</code></td>
<td align="center">0.00868993</td>
</tr>
<tr>
<td align="center">firm/firm_3</td>
<td align="center"><code>CANN.CANN_Psi.param_vol_1</code></td>
<td align="center">1.38809</td>
</tr>
<tr>
<td align="center">firm/firm_3</td>
<td align="center"><code>CANN.CANN_Psi.param_vol_2</code></td>
<td align="center">0</td>
</tr>
<tr>
<td align="center">firm/firm_3</td>
<td align="center"><code>iCANN.iCANNve_Psi.param_vol_1</code></td>
<td align="center">1.4392</td>
</tr>
<tr>
<td align="center">firm/firm_3</td>
<td align="center"><code>iCANN.iCANNve_Psi.param_vol_2</code></td>
<td align="center">0.0181262</td>
</tr>
<tr>
<td align="center">silken/silken_1</td>
<td align="center"><code>CANN.CANN_Psi.param_vol_1</code></td>
<td align="center">1.82729</td>
</tr>
<tr>
<td align="center">silken/silken_1</td>
<td align="center"><code>CANN.CANN_Psi.param_vol_2</code></td>
<td align="center">0</td>
</tr>
<tr>
<td align="center">silken/silken_1</td>
<td align="center"><code>iCANN.iCANNve_Psi.param_vol_1</code></td>
<td align="center">0.57882</td>
</tr>
<tr>
<td align="center">silken/silken_1</td>
<td align="center"><code>iCANN.iCANNve_Psi.param_vol_2</code></td>
<td align="center">0.0313496</td>
</tr>
<tr>
<td align="center">silken/silken_2</td>
<td align="center"><code>CANN.CANN_Psi.param_vol_1</code></td>
<td align="center">5.50729</td>
</tr>
<tr>
<td align="center">silken/silken_2</td>
<td align="center"><code>CANN.CANN_Psi.param_vol_2</code></td>
<td align="center">0.00442423</td>
</tr>
<tr>
<td align="center">silken/silken_2</td>
<td align="center"><code>iCANN.iCANNve_Psi.param_vol_1</code></td>
<td align="center">0.546386</td>
</tr>
<tr>
<td align="center">silken/silken_2</td>
<td align="center"><code>iCANN.iCANNve_Psi.param_vol_2</code></td>
<td align="center">0</td>
</tr>
</tbody>
</table>

## 下一步（P1）

1. 对照 `model_training/potential.py`、`energy.py`、`AddOn_networks.py` 还原前向；
2. 用论文报告的系数/曲线核对每个 run，确定最终模型；
3. 数值切线用有限差分校验，再进入 MuJoCo 标定。
