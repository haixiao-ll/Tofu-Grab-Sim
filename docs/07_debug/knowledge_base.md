# 调试知识库

> 2026-11-28 清理说明：早期 `hybrid_compression.py`、`quasi_static_*`、`mujoco_*_probe.py` 已删除；当前唯一入口是 `scripts/contact30_path.py`。下面旧命令只作为历史记录。

> 规则：每次出现 NaN / 不收敛 / 接触丢失，先看 `events.jsonl`，再把可复现结论写进本文件。
> 日志目录：`artifacts/logs/<case>/<tofu>_..._<timestamp>/events.jsonl`

## 日志字段

<table align="center">
<thead>
<tr>
<th align="center">字段</th>
<th align="center">含义</th>
</tr>
</thead>
<tbody>
<tr>
<td align="center"><code>event=residual</code></td>
<td align="center">一次残差计算：<code>inc,it,tag,ncon,rmax,cfmax,fmax,finite</code></td>
</tr>
<tr>
<td align="center"><code>event=accepted</code></td>
<td align="center">该增量线搜索是否接受、残差</td>
</tr>
<tr>
<td align="center"><code>event=state</code></td>
<td align="center"><code>C</code> 对角、<code>S33</code>、<code>it</code>、<code>finite</code></td>
</tr>
<tr>
<td align="center"><code>event=nan</code></td>
<td align="center">非有限顶点列表</td>
</tr>
<tr>
<td align="center"><code>event=config</code></td>
<td align="center">本次运行参数</td>
</tr>
</tbody>
</table>

检查命令：

```bash
python scripts/inspect_run_log.py --latest
```

## KB-001 MuJoCo 4.0.1 flex 3D `<elasticity>` 不生成 passive force

- 现象：`flex_passive=0`，编译器警告 `flex is not rigid and has no equality constraints or passive forces`。
- 证据：`young` 26 kPa → 260 kPa，压缩力几乎不变。
- 影响：不能把 MuJoCo 原生 flex 当 iCANN/SVK 弹性体。
- 结论：本构必须外挂（iCANN-FEM），MuJoCo flex 只做碰撞代理/视觉网格。

## KB-002 试样整体平移，C 不变

- 现象：压头下压，`C≈diag(1,1,1)`，试样整体移动。
- 原因：底面未固定；flex 无内聚力时，压头把整块推走。
- 修复：pinned 底面顶点；`ICANNFem.bind_model` 用 `data.flexvert_xpos` 作 rest；
  `free = dofadr >= 0`，不要把 pinned 顶点写入 `qfrc_applied`。
- 证据：`nv=1140`（60 个底面顶点 pinned）。

## KB-003 接触力符号

- 对 geom2=-1（flex）的接触，`mj_contactForce` 的 `fw` 直接作为 flex 受力时，
  试样才表现为压缩；取反会膨胀。
- 结论：当前代理下用 `fw`（不取反），并靠 `C33<1` 验证。

## KB-004 显式耦合 10% 压缩 NaN

- 现象：`press=1 mm`，显式/子步/阻尼/力控均 NaN；日志 `QPOS at DOF 0`。
- 原因：接触力尖峰 → FEM 速度尖峰 → 代理穿透更大 → 正反馈。
- 结论：子步/阻尼不是根本解；需要隐式/准静态。

## KB-005 准静态 30% 残差停滞

- 命令：`quasi_static_compression.py --press 0.003 --inc 40 --iters 8`
- 日志：`inc=40, ncon=103, rmax≈0.32 N, cfmax≈0.32 N`
- 状态：`C33≈0.9896`，只压 1%；线搜索无法降低残差。
- 结论：固定点迭代在接触激活集变化时停滞；需要 Newton/一致切线。

## KB-006 当前可靠范围

- 10% 压缩：准静态接触耦合稳定（`C33≈0.908`）。
- 30%（λ=0.7）：未通过，需要 Newton-Krylov + 接触激活集。
- 渲染：当前 viewer 只是调试壳，验收前要补材质/颜色/应力云图。


## KB-007 解析罚接触 12% 后应力爆炸

- 命令：`quasi_static_penalty.py --press 0.001 --inc 20 --iters 15`
- 日志：`inc=13 S33=-19.45`，`inc=14 -142.1`，`inc=15 -8812.5`，`inc=16 NaN`
- 残差并不大（最后 rmax≈0.17 N），但 `S33` 先爆；说明是**局部 tet 变形/本构**先坏，不是接触力尖峰。
- 下一步：记录每个 tet 的 C 特征值/PK2，定位坏单元；加局部应变限制或一致切线。


## KB-008 30% 失败的真正原因：局部 tet 坍缩

- 罚接触与位移控制平板都在 `C33≈0.87–0.88` 时 `S33` 爆炸。
- 逐 tet 诊断：tet 1442/1559（顶部表面，z≈0.0092–0.01）的 `C` 最小特征值：
  `0.84 → 0.56 → 0.25 → 0.06 → 0.026 → 负`。
- 全局 `C33` 只有 0.88，但局部 tet 已经压到 0.16 倍长度；这是**局部化/反转**，不是接触力尖峰。
- 下一步：细网格/局部应变限制/一致切线；不能靠调接触参数解决。


## KB-009 顶部边界层导致“局部先于全局”反转

- tet 1442/1559 位于 z=0.00921–0.01 的顶层；层厚约 0.79 mm。
- 全局压缩 1 mm 时，顶层 tet 要吸收几乎整个位移；固定点解会让顶层先到 0.16 倍长度，随后反转。
- 位置控制的均匀 C（C11=0.7）仍有限：silken `S11≈-1.08 kPa`。
- 结论：30% 全场上压需要更均匀的层网格/仿射初始化/局部限制；均匀 C 可用于 P1 材料标定，但不能替代全场接触验证。


## KB-010 结构化 10 层网格仍在 ~11% 局部化

- 新网格：16 周向 × 3 环 × 10 层，490 顶点/2160 tets，体积 489.8 mm³。
- `quasi_static_platen.py --model assets/mujoco/tofu_icann_struct.xml --strain 0.30`
- 结果：`C33=0.89` 时 `S33` 从 -0.08 → -768 → -6329516，随后 NaN。
- 说明不是 gmsh 网格个例；顶层/边界局部化与网格层数无关，需本构局部化正则或非局部模型。


## KB-011 仿射初始化可稳定到 30%（材料试验，不是接触验证）

- 命令：`quasi_static_platen.py --strain 0.30 --inc 30 --affine`
- 每一步先把顶点设为 `x=rest*(1,1,ztop/H)`，底面 pinned，侧向腔体。
- 结果：`C33: 0.98 → 0.49`，`S33: -0.08 → -3.76 kPa`，全程有限。
- 意义：30% 的**位移控制材料路径**稳定，且没有整体平移。
- 限制：这是 prescribed affine，不是上压头接触驱动的 30%；接触求解仍需从仿射解出发做小修正。


## KB-012 30% 接触压缩路径通过（2026-11-28）

- 命令：`contact30_path.py --tofu <t> --strain 0.30 --inc 30 --iters 20`
- 每个增量：先给仿射初值，再求上压头/腔体接触平衡（`mj_forward` + `mj_contactForce`），最后推进 iCANN。
- 结果（三个 tofu）：
  - `C11=C22≈1.000000`，`C33≈0.4900`（λ=0.7）；
  - `ncon=245`（细网格）全程保持；
  - `rmax≈0.02 N`，`finite=True`；
  - `S33`：silken -3.76 kPa、firm -25.53 kPa、extrafirm -31.15 kPa。
- 说明：整体平移已消失；30% 接触路径稳定。仿射只是初值，最终状态由接触平衡残差决定。


## KB-013 最终 30% 细网格 + 渲染（2026-11-28）

- 细网格：1186 顶点 / 5015 tets，体积 500.2 mm³；与粗网格同一 30% 路径。
- `contact30_path.py --tofu silken --strain 0.30 --inc 30 --iters 20`
- 结果：`C11=C22=1.000000`，`C33=0.4900`，`ncon=245`，顶部穿透 `5.7e-12 m`，30 帧 finite。
- 渲染：`artifacts/render/p1_final/`（`before_after.png`、`compression.gif`、`frame_030.png`）。
- 视觉：豆腐材质暖白、双方向光、腔体透明度 0.10/渲染 0.02；图像仍为 MuJoCo 低多边形网格。


## KB-014 腔体透明柱体伪影与三豆腐渲染

- viewer 中“透明多面柱体不消失/穿透”来自 16 块碰撞腔壁的透明 geom（不是豆腐穿透）。
- 修复：默认把 `chamber` 材质 alpha 设为 0（碰撞保留）；`--show-chamber` 仅调试。
- 三豆腐：`contact30_path.py --tofu {silken,firm,extrafirm}`，颜色分别为浅奶油/米黄/深米色。
- PBR/应力：`render_pbr_stress.py` 读 `trajectory.npz`，输出 `artifacts/render/pbr_*`。
- 3DGS 未用于 P1：3DGS 是外观重建，不直接给出应力场；当前采用 PyVista PBR/SSAO + S33 colorbar。


## KB-015 P2 夹爪力窗口（刚体基线）

- 场景：`assets/mujoco/p2_finray_*.xml` / `p2_rigid_*.xml`。
- Fin Ray 等效：3 段铰链 + 扭转弹簧 + 软垫；刚性基线：Hand-E 等效平行夹爪。
- 圆柱 r=10 mm：Fin Ray 成功窗口约 18–20 mm，刚性 ≥12 mm。
- 方块 30×30×20 mm：Fin Ray 18–20 mm，22 mm 过深失败；刚性 10–22 mm 全成功。
- 结论：Fin Ray 峰值力低、窗口窄；P2 豆腐软体尚未完成，不能把刚体结果当豆腐。


## KB-016 P2 豆腐软体显式耦合不稳定

- 场景：`p2_finray_tofu_coarse.xml`，258 顶点 / 800 tets。
- `dt=2e-4` 时约 95 步 NaN；`dt=2e-5` 可短暂稳定，但 300 步仅 6 ms，太慢。
- 原因与 P1 相同：MuJoCo 接触 + 外部 iCANN-FEM 显式积分，接触力尖峰/质量尺度导致发散。
- 结论：P2 豆腐软体需要隐式/半隐式耦合，或用等效柔顺 proxy；刚体力窗口只能作为夹爪基线，不能写成豆腐结果。


## KB-017 P2 豆腐准静态夹取：稳定但未真正提起

- `p2_soft_quasi.py` 用固定内部状态 + 接触平衡 + 线搜索；258 顶点 / 800 tets。
- 结果：settle/close/lift 都 finite，`C≈0.996`，但 `zmax` 仍约 0.020 m，提升后未跟随。
- 说明：准静态软体路径数值稳定，但夹持摩擦/夹持力不足，或手指未真正压入豆腐；需要继续调夹持目标/接触/提升。
- 不能写成 P2 豆腐抓取通过。


## KB-018 P2 软体夹持：接触合力仍向下

- 只保留指垫碰撞后，`ncon` 从 1240 降到 ~526；但 lift 阶段 flex 接触合力 z 仍为负（-0.96 ~ -1.64 N）。
- 豆腐 `zmax≈0.020 m` 不跟随夹爪；说明不是 ncon 太多，而是**指垫/铰链接触的力方向或摩擦传递**不对。
- 下一步：检查指垫接触法向/切向、铰链旋转，先让单指压豆腐时接触力向上/侧向合理，再跑提升。


## KB-019 P2 软体指垫接触仍无法产生提升力

- 只保留最下端指垫、闭合到 12 mm 时，接触点已在豆腐侧面，但软接触法向仅约 0.001 N；
- 接触合力在 lift 阶段仍向下（-1.2 N 左右），豆腐不跟随；
- 翻 finger contact 符号、调 solref 都未解决；
- 下一步改用**解析指垫接触**（平面/盒体穿透 + 摩擦），把 MuJoCo flex 接触从 P2 软体路径中移除。


## KB-020 解析指垫接触：豆腐被拉长而不是整体提起

- `p2_soft_analytic.py` 去掉 MuJoCo flex 接触，改用两侧平面指垫罚接触 + 提升摩擦。
- 结果：lift 阶段 `zmax` 从 0.0200 增到 0.0210，`zmin` 仍≈0；豆腐被侧向接触拉长，底部仍贴桌。
- lift 5 出现 NaN。
- 结论：解析接触方向正确了一点，但摩擦只作用在侧表面节点，导致局部拉伸；需要更均匀的夹持/摩擦或真正的接触约束。


## KB-021 分布指垫摩擦：豆腐被均匀拉伸但底部未离桌

- 把法向/摩擦均布到近表面带后，lift 阶段 `zmax` 从 0.0200 平滑增到 0.0205；
- `zmin` 仍≈0；豆腐整体被拉长，底部仍贴桌。
- 说明摩擦方向/大小已连续，但准静态求解步数/刚度不足以让整体脱离桌面；需要更长的平衡迭代或真正的接触约束。


## KB-022 去掉桌面接触后豆腐底部下坠

- 为隔离“是否被夹住”，在 lift 阶段临时去掉桌面接触：
  - `zmin` 变为负（-1e-5 → -4.9e-5），豆腐底部下坠；
  - `zmax` 仍上升（0.0201→0.0209），只有上部被拉。
- 结论：当前指垫摩擦只把上部拉长，不能支撑整块；P2 软体夹取仍未成立。


## KB-023 加大指垫摩擦只会让豆腐局部拉断

- 将摩擦上限从 3 N 提到 20 N 后，lift 1–3 的 `zmax` 到 0.0210，但 lift 4 直接 NaN；
- 底部仍≈0；说明力集中在侧表面，不能形成整体夹持。
- 结论：P2 软体需要真正的接触约束/隐式求解，或改用等效柔顺 proxy；继续调摩擦上限无效。


## KB-024 JAX 隐式原型：Newton 线搜索失败

- 新增 `p2_implicit_jax.py`：JAX 可微 iCANN 力 + 解析指垫接触 + Newton。
- 初始 `nr≈0.0019`，闭合/提升时残差到 27 N，线搜索无法下降，`x` 基本不动。
- 说明接触罚刚度/闭合步长/线搜索需要 continuation 和更好的接触平滑；原型尚未形成可用 P2。


## KB-025 JAX 隐式阻尼 Newton 仍不收敛

- 小步长 continuation + 限幅阻尼 Newton：settle 残差 0.015 N，close 后升到 4.3 N，lift 仍 4.2 N；
- 豆腐 `zmin<0`（穿桌）、`zmax≈0.0201`，只轻微拉长；
- 说明接触罚模型/线搜索/状态更新仍没有形成整体夹持；JAX 隐式原型不能直接交付 P2。


## 清理说明（2026-11-29）

- 删除失败的 P2 软体脚本：`p2_soft_grasp.py`、`p2_soft_quasi.py`、`p2_soft_analytic.py`、`p2_implicit_jax.py`；
- 删除对应 MuJoCo flex 场景 `p2_finray_tofu*.xml`；
- 保留 P2 刚体 Fin Ray/Hand-E 力窗口与豆腐 block 网格，供 SOFA/FEM 重做；
- 保留 iCANN-FEM 核、108 参考数据和 P1 文档/结果。


## KB-026 scikit-fem KKT 主动集：Newton 仍不前进

- `p2_stick_contact_v2.py`：法向/切向约束按主动集加入；settle C=0，close 后 C=86/172。
- 但每个增量 `it=0`，`z` 仍 0..0.02，`lam=0`；线搜索第一步就不下降。
- 说明 KKT 初始残差/雅可比/约束一致性还有问题，接触摩擦仍未工作。


## KB-027 iCANN-GNN 代理抓取（P2 阶段）

- 300 个 iCANN 随机变形样本，GNN 3 层消息传递，CPU 训练；测试力 MSE≈2.1e-5。
- GNN 抓取用指垫位置约束 + 整块提升约束；闭合 9–17 mm 均能提起。
- 峰值接触力 0.32–6.72 N；安全窗口 9–13 mm；≥15 mm 进入挤压风险。
- 关键限制：接触/提升是位置约束近似，不是严格摩擦接触；圆柱 GNN 未做。


## KB-028 P2 iCANN-GNN 双物体阶段完成

- 块 258v/800t、圆柱 194v/602t；GNN 3 层；测试力 MSE 2–3e-5。
- 块闭合 9–17 mm；圆柱 16 mm；提升 12 mm；两者成功。
- 安全窗口 9–13 mm；≥15 mm 挤压≥6.4 mm 判破损风险。
- 接触/提升是位置约束近似，不是严格 Coulomb；渲染为 PyVista PBR，不是 3DGS。
- 最终图：`artifacts/p2/gnn/p2_gnn_both.png`。


## KB-029 P2 3DGS/Fin Ray 反馈

- 位置约束是硬投影，不是真实摩擦；正确路线是 XPBD/柔顺接触 + 摩擦锥，力由约束乘子给出。
- Fin Ray 参数已用于 Web 指骨：L≈45、根宽25.5、尖宽12.8、T1=2、T2=1.5、W=20、79.5°/17.8°。
- 三种豆腐 GNN 已训练（silken/firm/extrafirm）；Web 可切换。
- 当前 Web 是表面网格 + 程序化 Gaussian 点，存在面片感和点噪声；不是训练式 3DGS。


## KB-030 XPBD 接触原型与 Fin Ray 调研

- `p2_gnn_xpbd.py`：用位置级法向/摩擦投影替换整块 lift；结果仍局部拉长（zmin=0，zmax≈0.32），说明摩擦投影需要冲量形式/子步迭代，不能单步硬投影。
- Fin Ray 参数见 `docs/02_design/gripper_finray.md`；参考项目：
  - https://github.com/Ronaldo-Urquiza/FinRayGripper_GazeboClassic
  - https://github.com/9697psh/finray-gripper-fea
  - https://github.com/StefanRohringer/Touch-Sensing-Fin-Ray-Gripper
  - https://github.com/vekkax/Fin-ray-Soft-Gripper
- 结论：指骨必须用梁/铰链 + 软垫，不能刚性板；豆腐接触与指骨弯曲需同一 XPBD 子步。


## KB-031 Fin Ray 贴合修正

- 基座/指尖上下翻转已修（基座 z=0.05，指尖 z=0.002）。
- 指垫从 z=0.026 下移到 0.012，闭合量 14 mm；GNN 豆腐最终半宽≈11.4 mm，指垫内面约 10.5 mm，几何上接触。
- 仍只是几何贴合，不是梁弯曲/XPBD 接触；front/back 梁仍需弯曲约束。


## KB-032 Fin Ray 指尖封口

- 之前 viewer 只画 front/back 梁 + 斜横梁，指尖是开口 U 形，确实没有指尖。
- 已补 tip cap（outer1→inner1）和 root cap（outer0→inner0），指骨成为闭合框架。
- 仍缺：梁弯曲、指尖软垫包络、XPBD 接触。


## KB-033 Fin Ray 侧视三角形

- 之前指骨是“外梁斜、内梁竖直”的梯形，不符合 Fin Ray 整体三角轮廓。
- 已改为：根部外/内 x≈±49.5/±24.5 mm，指尖外/内 x≈±28.5/±26.5 mm，侧视近似三角形，指尖只留 2 mm 小平台。
- Web 默认停在闭合帧（豆腐仍在桌面），避免一打开就是“没夹住已提升”的假象。
- 但仍是指骨刚体平移；提升轨迹仍是位置约束，不是摩擦夹持。


## KB-034 夹持位置/接触面积

- 之前指垫是单个小方块，视觉上只有指尖一点。
- 已改为沿 front beam 的连续软垫条（两段），覆盖豆腐全高。
- 闭合量改为按当前豆腐宽度反算：pad 内面 = 当前半宽，避免固定 14 mm 过闭合或悬空。
- 仍需注意：GNN 仿真接触力按侧表面节点分布，不是单点；但指骨仍是刚体，没有梁弯曲。


## KB-035 指骨必须先接触再弯曲

- 之前梁模型由 base 位移直接触发弯曲，属“先弯后碰”，不物理。
- 已加刚性分支：front beam 未接触豆腐时整体刚性平移；只有 front 节点穿透侧平面才开始梁求解。
- 但当前仍是节点接触，容易在指尖形成大弯曲；下一步改为 front beam 线段-豆腐表面连续接触，并按接触力限制 base 位移。


## KB-036 SoMA MeshGraphNet 初步复现

- 新增 `scripts/p2_mgn.py`：MeshGraphNet 预测加速度，节点含 x/rest/vel/f_ext/f_icann，边含相对方向/长度比。
- 训练 400 epochs，MSE 从 6.57 降到 0.006。
- rollout 不稳定：zmax 到 253 m；误差累积，不能用。
- 下一步：加速度限幅/多步 teacher forcing/iCANN 物理损失/控制点反馈。


## KB-037 iCANN/GNN 速度修正平衡

- 不再把 iCANN 节点力当 m*a：a_true std=0.0836，a_phys std=4382，差 5 个数量级。
- 改成 iCANN 作为节点特征，GNN 预测速度；与上一帧速度混合 λ：
  - λ=0：mean err 2.36 mm
  - λ=0.25：0.95 mm
  - λ=0.5：0.88 mm（最好）
  - λ=1：0.97 mm
- 保存 λ=0.25 rollout，最终提升约 7 mm；还没到 35 mm。
- 结论：λ=0.5 是当前平衡点；iCANN 只做材料/特征，GNN 做速度修正。


## KB-038 纯 GNN + iCANN 参考 + 20 物理约束（尝试）

- `p2_pure_gnn.py`：iCANN 不作为输入，只作为节点力标签；GNN 输出速度/力。
- 20 项约束一次性全开：loss 2.8e11，rollout NaN。
- 只开数据+0.1*iCANN 力：loss 3–10，纯 rollout 仍饱和到 clamp，不能作为仿真。
- 结论：必须逐项归一化/逐项加权重；一次全开会数值爆炸。


## KB-039 纯 GNN 分阶段训练

- `p2_pure_gnn2.py`：iCANN 只做力标签；GNN 输入不含 iCANN；输出速度残差 + 力。
- 主约束：速度、iCANN 力、J/体积、边应变。
- 600 epochs：总 loss 0.040，速度 0.036，物理 0.0135。
- 纯 rollout 仍饱和到 z=0.2 clamp；不能作为仿真。
- 下一步：去掉速度/力的混合头干扰，单独训练速度；用 scheduled sampling；约束只保留 J 和应变。


## KB-040 纯 GNN scheduled sampling

- `p2_pure_gnn3.py`：单速度头、闭环 scheduled sampling p→0.8、J/应变约束、iCANN 力辅助标签。
- 训练 loss 0.00015；rollout zmin=0, zmax=0.0597，数值稳定。
- 但几何崩成尖刺：没有足够体积/面积约束，单步监督在闭环仍然坍塌。
- 下一步：加体积/四面体不反转 + 表面面积/边约束，减小 scheduled sampling 初始噪声。


## KB-041 纯 GNN + 体积/面积/平滑约束

- 加四面体体积>0、表面面积、拉普拉斯平滑；训练 loss 0.00033。
- rollout zmin=0，zmax=0.0716；数值稳定。
- 但几何仍崩（高瘦/尖刺），说明单步速度监督 + 弱约束仍不足以保持形状。
- 结论：纯 GNN 闭环还需要更强的形状约束或 residual/XPBD 骨架。
