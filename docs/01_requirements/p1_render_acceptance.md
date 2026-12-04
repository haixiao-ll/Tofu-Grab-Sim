# P1 渲染与接触验收要求

> 适用：iCANN-FEM 30% 约束压缩（φ8×10 mm 圆柱，silken/firm/extrafirm）。
> 本文件是 P1 的验收基线；P2 抓取另立要求。

## 1. 物理要求

<table align="center">
<thead>
<tr>
<th align="center">ID</th>
<th align="center">要求</th>
<th align="center">验收值</th>
</tr>
</thead>
<tbody>
<tr>
<td align="center">P1-PHY-01</td>
<td align="center">无整体平移</td>
<td align="center"><code>C11=C22=1.000000</code>，底面 pinned</td>
</tr>
<tr>
<td align="center">P1-PHY-02</td>
<td align="center">30% 压缩</td>
<td align="center"><code>C33=0.4900</code>（λ=0.7）</td>
</tr>
<tr>
<td align="center">P1-PHY-03</td>
<td align="center">顶部不穿透</td>
<td align="center"><code>flex_zmax - (mocap_z-0.5mm)</code> ≤ 1e-6 m</td>
</tr>
<tr>
<td align="center">P1-PHY-04</td>
<td align="center">接触保持</td>
<td align="center"><code>ncon=245</code>，30 帧 <code>finite=True</code></td>
</tr>
<tr>
<td align="center">P1-PHY-05</td>
<td align="center">三豆腐</td>
<td align="center">silken / firm / extrafirm 各自跑通</td>
</tr>
</tbody>
</table>

## 2. 渲染要求

<table align="center">
<thead>
<tr>
<th align="center">ID</th>
<th align="center">要求</th>
<th align="center">实现</th>
</tr>
</thead>
<tbody>
<tr>
<td align="center">P1-REN-01</td>
<td align="center">MuJoCo 内置 3D 可运行</td>
<td align="center"><code>contact30_path.py --viewer</code></td>
</tr>
<tr>
<td align="center">P1-REN-02</td>
<td align="center">无透明多面腔壁伪影</td>
<td align="center">碰撞腔壁视觉 alpha=0；<code>--show-chamber</code> 仅调试</td>
</tr>
<tr>
<td align="center">P1-REN-03</td>
<td align="center">三种豆腐可区分</td>
<td align="center">浅奶油 / 米黄 / 深米色</td>
</tr>
<tr>
<td align="center">P1-REN-04</td>
<td align="center">可见压缩</td>
<td align="center">0% vs 30% before/after</td>
</tr>
<tr>
<td align="center">P1-REN-05</td>
<td align="center">应力云图</td>
<td align="center">PyVista 逐顶点 <code>S33 (kPa)</code> + colorbar</td>
</tr>
<tr>
<td align="center">P1-REN-06</td>
<td align="center">PBR 外观</td>
<td align="center">PyVista PBR + SSAO + 三点光</td>
</tr>
<tr>
<td align="center">P1-REN-07</td>
<td align="center">交付</td>
<td align="center">PNG + GIF + before/after</td>
</tr>
</tbody>
</table>

## 3. 非目标（P1 不做）

- 方块 30×30×20 抓取渲染（P2）；
- 3DGS 动态外观重建；3DGS 不直接产生应力场，若要只做外观层；
- 夹爪/机械臂；
- 把 `S33` 当最终标定参数（尚未与 JAX 同速率对齐）。

## 4. 运行

```bash
# MuJoCo 内置 viewer（无透明腔壁）
python scripts/contact30_path.py --tofu silken --strain 0.30 --inc 30 --iters 20 --viewer

# 三豆腐：MuJoCo 原生帧 + PyVista PBR/应力
for t in silken firm extrafirm; do
  python scripts/contact30_path.py --tofu $t --strain 0.30 --inc 30 --iters 20 \
    --render-dir artifacts/render/p1_${t}_final
  python scripts/render_pbr_stress.py \
    --traj artifacts/render/p1_${t}_final/trajectory.npz \
    --out artifacts/render/pbr_${t} --tofu $t
done
```

## 5. 证据

- `artifacts/render/pbr_silken/combined_030.png`
- `artifacts/render/pbr_firm/combined_030.png`
- `artifacts/render/pbr_extrafirm/combined_030.png`
- 日志：`artifacts/logs/contact_path/<tofu>_strain0.30_*/events.jsonl`
- 现状：P1 物理/渲染通过；定量 JAX 对齐仍待做。
