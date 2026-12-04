# paper108 · JAX 原版 iCANN 验证

<table align="center">
<thead>
<tr>
<th align="center">tofu</th>
<th align="center">n</th>
<th align="center">median R²</th>
<th align="center">trimmed mean R²</th>
<th align="center">R²&gt;0.9</th>
<th align="center">median RMSE (kPa)</th>
<th align="center">mean axial RMSE</th>
<th align="center">mean peak err</th>
</tr>
</thead>
<tbody>
<tr>
<td align="center">silken</td>
<td align="center">34</td>
<td align="center">1.0000</td>
<td align="center">1.0000</td>
<td align="center">32/34</td>
<td align="center">0.0000</td>
<td align="center">0.0683</td>
<td align="center">0.1495</td>
</tr>
<tr>
<td align="center">firm</td>
<td align="center">33</td>
<td align="center">1.0000</td>
<td align="center">1.0000</td>
<td align="center">32/33</td>
<td align="center">0.0000</td>
<td align="center">0.3144</td>
<td align="center">0.6754</td>
</tr>
<tr>
<td align="center">extrafirm</td>
<td align="center">33</td>
<td align="center">0.8433</td>
<td align="center">0.8561</td>
<td align="center">16/33</td>
<td align="center">1.4072</td>
<td align="center">2.3542</td>
<td align="center">6.8237</td>
</tr>
</tbody>
</table>

逐条明细见 `artifacts/p1/icann_jax_validation.csv`。
