# 应力符号：论文位置与我们的现状

> 目的：给 D2 提供可核对的位置。
>
> **最终决定（2026-11-27）：B —— 内部统一压缩为负。** 代码已按此实现。

<p align="center">
  <img src="d2_sign_evidence.png" width="360" alt="论文符号证据（页 4 / 页 16 截取）">
</p>

## 1. 论文里的位置

<table align="center">
<thead>
<tr>
<th align="center">位置</th>
<th align="center">内容</th>
<th align="center">对符号的意义</th>
</tr>
</thead>
<tbody>
<tr>
<td align="center"><strong>PDF 第 4 页，§2 Data processing</strong></td>
<td align="center">定义轴向 stretch <code>λ = l/L</code> 与轴向 Second Piola–Kirchhoff 应力 <strong><code>S = F/(Aλ)</code></strong>；<code>F</code> 是流变仪记录的原始力，<code>A = π(4 mm)²</code></td>
<td align="center"><strong>公式本身没有额外负号</strong>；符号完全由 <code>F</code> 决定</td>
</tr>
<tr>
<td align="center"><strong>PDF 第 4 页，Eq. (6)–(7)</strong></td>
<td align="center">热力学一致定义 <strong><code>S := 2 ∂ψ/∂C</code></strong>，并分解为 <code>S = S_eq + S_neq</code></td>
<td align="center">压缩时 <code>S</code> 为负，是本构/加载方向的自然结果</td>
</tr>
<tr>
<td align="center"><strong>PDF 第 11 页，Fig. 9</strong></td>
<td align="center">三压缩/双压缩的应力历史 <code>S(t)</code></td>
<td align="center">论文图按压缩为负绘制</td>
</tr>
<tr>
<td align="center"><strong>PDF 第 16 页，§5</strong></td>
<td align="center">60%/s 平均峰值：silken <strong>-3.74±0.86</strong>、firm <strong>-18.91±5.50</strong>、extrafirm <strong>-42.84±16.22 kPa</strong></td>
<td align="center">论文正文明确用负值报告压缩峰值</td>
</tr>
</tbody>
</table>

结论：**论文没有在公式里硬编码“压缩为负”**；它是 `S = F/(Aλ)` + 记录到的 `F` 的符号约定。论文的 `F` 在压缩时为负，所以 `S` 为负。

## 2. 我们的数据现状

- Zenodo 原始 `Normal force (N)` 在压缩时是**正**的（所有曲线在最小 gap 处 F>0）。
- 因此按同一公式 `S = F/(Aλ)`，我们算出的 `S` 在压缩时为正。
- 这只是**符号约定不同**，不是数据错误，也不影响拟合（只要全流程一致）。

## 3. 两个可选约定

<table align="center">
<thead>
<tr>
<th align="center">方案</th>
<th align="center">内部存储</th>
<th align="center">与论文对比</th>
<th align="center">优点</th>
<th align="center">风险</th>
</tr>
</thead>
<tbody>
<tr>
<td align="center"><strong>A. 压缩为正（推荐）</strong></td>
<td align="center"><code>S = +F/(Aλ)</code></td>
<td align="center">绘图/报告乘 -1</td>
<td align="center">与原始数据一致；工程上“压缩=正”更直观；力限/安全力窗口全是正数</td>
<td align="center">与论文图并排时要记得翻转</td>
</tr>
<tr>
<td align="center"><strong>B. 压缩为负（论文一致）</strong></td>
<td align="center"><code>S = -F/(Aλ)</code></td>
<td align="center">直接对齐</td>
<td align="center">与论文公式/图完全一致；评审时不用解释</td>
<td align="center">原始数据要先翻符号；所有阈值/损失都要检查</td>
</tr>
</tbody>
</table>

**最终采用 B（压缩为负）**：数据层 `S = -F/(Aλ)`，与论文图 9/10、正文 -3.74/-18.91/-42.84 kPa 完全一致；所有阈值/损失/绘图统一用负值，不再二次翻转。

## 4. 已确认

- **选定 B**：内部压缩为负。
- 已改：`src/tofu_sim/data/zenodo.py`（`S = -F/(Aλ)`）、数据卡公式与说明、测试断言。
- 后续所有拟合/绘图/控制阈值都直接用负值，不再翻转。

> 截图只用于本次核对，未提交到 git（版权考虑）。
