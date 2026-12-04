# P2 夹取验收要求与当前状态

## 1. 目标

用 Fin Ray 柔性夹爪与刚性基线，完成豆腐抓取的安全力窗口、滑移/破损判据、日志和可复现实验；P2 通过后再做 PhysTwin/Blender 效果渲染。

## 2. 当前已实现（P2 基线）

- 三指等效 Fin Ray：每指 3 段铰链 + 扭转弹簧 + 软接触垫；
- 刚性平行夹爪基线（Hand-E 等效几何）；
- 圆柱 r=10 mm / 方块 30×30×20 mm 刚体抓取；
- 闭合→提升力窗口：`scripts/p2_force_window.py`；
- 日志：`artifacts/p2/logs/.../events.jsonl`；
- 力窗口图：`artifacts/p2/p2_force_windows.png`。

### 圆柱 r=10 mm（闭合目标 10–22 mm）

- Fin Ray：约 18–20 mm 成功，力峰值 <1.1 N；
- 刚性：≥12 mm 成功，力峰值可达 13.5 N。

### 方块 30×30×20 mm

- Fin Ray：18–20 mm 成功，22 mm 反而失败（过深/翻转）；
- 刚性：10–22 mm 全部成功，力峰值 2.6–9.9 N。

结论：Fin Ray 的被动包络降低接触力峰值，但窗口更窄；这是 P2 需要报告的双柔顺特性。

## 3. 待完成

<table align="center">
<thead>
<tr>
<th align="center">ID</th>
<th align="center">要求</th>
<th align="center">状态</th>
</tr>
</thead>
<tbody>
<tr>
<td align="center">P2-01</td>
<td align="center">刚体圆柱/方块力窗口</td>
<td align="center">完成</td>
</tr>
<tr>
<td align="center">P2-02</td>
<td align="center">Fin Ray vs 刚性基线</td>
<td align="center">完成</td>
</tr>
<tr>
<td align="center">P2-03</td>
<td align="center">豆腐圆柱/方块软体抓取</td>
<td align="center">未完成</td>
</tr>
<tr>
<td align="center">P2-04</td>
<td align="center">安全力窗口 + 滑移/破损</td>
<td align="center">未完成（豆腐）</td>
</tr>
<tr>
<td align="center">P2-05</td>
<td align="center">日志/知识库/验收单</td>
<td align="center">进行中</td>
</tr>
<tr>
<td align="center">P2-06</td>
<td align="center">P2 渲染（Blender/3DGS + 接触/边缘应力）</td>
<td align="center">未开始，等 P2 物理通过</td>
</tr>
</tbody>
</table>

## 4. 非目标

- 不在 P2 前做 Blender/3DGS 成品渲染；
- 不把刚体结果写成豆腐结果；
- 不把 Fin Ray 等效铰链写成 CBCM 精确复刻。

## 5. 运行

```bash
python scripts/build_p2_gripper.py --steps 1
python scripts/build_p2_rigid.py
python scripts/build_p2_block.py

python scripts/p2_force_window.py \
  --xml assets/mujoco/p2_finray_gripper.xml --out artifacts/p2
python scripts/p2_force_window.py \
  --xml assets/mujoco/p2_rigid_gripper.xml --out artifacts/p2_rigid
python scripts/p2_force_window.py \
  --xml assets/mujoco/p2_finray_block.xml --out artifacts/p2_block_finray
python scripts/p2_force_window.py \
  --xml assets/mujoco/p2_rigid_block.xml --out artifacts/p2_block_rigid
```
