# paper108 子集清单

> 由 `scripts/build_paper108_manifest.py` 从论文训练代码自动还原。
> 论文的 108 = 77 条训练（`files_3`）+ 31 条测试（双压缩）；
> Zenodo 共 123 条，多出的 15 条是训练代码未使用的文件。

- 全量：123
- paper108：108
- 未使用：15

## 计数

<table align="center">
<thead>
<tr>
<th align="center">tofu</th>
<th align="center">split</th>
<th align="center">condition</th>
<th align="center">n</th>
</tr>
</thead>
<tbody>
<tr>
<td align="center">extrafirm</td>
<td align="center">test</td>
<td align="center">test</td>
<td align="center">10</td>
</tr>
<tr>
<td align="center">extrafirm</td>
<td align="center">train</td>
<td align="center">rate20</td>
<td align="center">9</td>
</tr>
<tr>
<td align="center">extrafirm</td>
<td align="center">train</td>
<td align="center">rate40</td>
<td align="center">8</td>
</tr>
<tr>
<td align="center">extrafirm</td>
<td align="center">train</td>
<td align="center">rate60</td>
<td align="center">9</td>
</tr>
<tr>
<td align="center">firm</td>
<td align="center">test</td>
<td align="center">test</td>
<td align="center">11</td>
</tr>
<tr>
<td align="center">firm</td>
<td align="center">train</td>
<td align="center">rate20</td>
<td align="center">8</td>
</tr>
<tr>
<td align="center">firm</td>
<td align="center">train</td>
<td align="center">rate40</td>
<td align="center">8</td>
</tr>
<tr>
<td align="center">firm</td>
<td align="center">train</td>
<td align="center">rate60</td>
<td align="center">9</td>
</tr>
<tr>
<td align="center">silken</td>
<td align="center">test</td>
<td align="center">test</td>
<td align="center">10</td>
</tr>
<tr>
<td align="center">silken</td>
<td align="center">train</td>
<td align="center">rate20</td>
<td align="center">9</td>
</tr>
<tr>
<td align="center">silken</td>
<td align="center">train</td>
<td align="center">rate40</td>
<td align="center">9</td>
</tr>
<tr>
<td align="center">silken</td>
<td align="center">train</td>
<td align="center">rate60</td>
<td align="center">8</td>
</tr>
</tbody>
</table>

## 未使用的 15 条

<table align="center">
<thead>
<tr>
<th align="center">tofu</th>
<th align="center">split</th>
<th align="center">condition</th>
<th align="center">specimen</th>
</tr>
</thead>
<tbody>
<tr>
<td align="center">extrafirm</td>
<td align="center">train</td>
<td align="center">rate20</td>
<td align="center">conf-compr_extrafirm_train_20pc_10</td>
</tr>
<tr>
<td align="center">extrafirm</td>
<td align="center">train</td>
<td align="center">rate40</td>
<td align="center">conf-compr_extrafirm_train_40pc_10</td>
</tr>
<tr>
<td align="center">extrafirm</td>
<td align="center">train</td>
<td align="center">rate40</td>
<td align="center">conf-compr_extrafirm_train_40pc_9</td>
</tr>
<tr>
<td align="center">extrafirm</td>
<td align="center">train</td>
<td align="center">rate60</td>
<td align="center">conf-compr_extrafirm_train_60pc_10</td>
</tr>
<tr>
<td align="center">firm</td>
<td align="center">train</td>
<td align="center">rate20</td>
<td align="center">conf-compr_firm_train_20pc_10</td>
</tr>
<tr>
<td align="center">firm</td>
<td align="center">train</td>
<td align="center">rate20</td>
<td align="center">conf-compr_firm_train_20pc_11</td>
</tr>
<tr>
<td align="center">firm</td>
<td align="center">train</td>
<td align="center">rate20</td>
<td align="center">conf-compr_firm_train_20pc_9</td>
</tr>
<tr>
<td align="center">firm</td>
<td align="center">train</td>
<td align="center">rate40</td>
<td align="center">conf-compr_firm_train_40pc_10</td>
</tr>
<tr>
<td align="center">firm</td>
<td align="center">train</td>
<td align="center">rate40</td>
<td align="center">conf-compr_firm_train_40pc_9</td>
</tr>
<tr>
<td align="center">firm</td>
<td align="center">train</td>
<td align="center">rate60</td>
<td align="center">conf-compr_firm_train_60pc_10</td>
</tr>
<tr>
<td align="center">firm</td>
<td align="center">train</td>
<td align="center">rate60</td>
<td align="center">conf-compr_firm_train_60pc_11</td>
</tr>
<tr>
<td align="center">silken</td>
<td align="center">train</td>
<td align="center">rate20</td>
<td align="center">conf-compr_silken_train_20pc_10</td>
</tr>
<tr>
<td align="center">silken</td>
<td align="center">train</td>
<td align="center">rate40</td>
<td align="center">conf-compr_silken_train_40pc_10</td>
</tr>
<tr>
<td align="center">silken</td>
<td align="center">train</td>
<td align="center">rate60</td>
<td align="center">conf-compr_silken_train_60pc_10</td>
</tr>
<tr>
<td align="center">silken</td>
<td align="center">train</td>
<td align="center">rate60</td>
<td align="center">conf-compr_silken_train_60pc_9</td>
</tr>
</tbody>
</table>

## 使用方式

后续 `discover_curves(..., manifest=...)` 只保留 `paper108=1` 的行；
原始文件不删除，15 条未使用文件保留作敏感性/失败分析。

复现：`python scripts/build_paper108_manifest.py`
