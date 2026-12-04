# 决策记录（ADR 简版）

> 记录“为什么这样选”，避免后面反复推翻。新决策追加，不删旧记录。

## D001 仿真平台：MuJoCo

- 状态：已确认
- 决策：MuJoCo 4.0.1 + `Tofu Grab-Sim` 环境；不把 Isaac/Warp 作为主平台。
- 理由：刚体/接触/机械臂成熟；flex 可做软体；与 Panda 模型、控制代码耦合简单；用户环境已装好。
- 代价：flex 不表达孔隙弹性；需要等效标定/自研 passive force 备选。

## D002 豆腐材料：提取论文参数 + 重实现前向

- 状态：已确认
- 决策：不重训 JAX iCANN；从 Zenodo 权重/论文系数提取，NumPy/PyTorch 重实现前向，再用 MuJoCo 标定。
- 理由：Windows 上 JAX 兼容性差；论文已给最终模型；重实现便于嵌入控制和代理。
- 风险：权重与论文系数的缩放/符号需要 P1 核对。

## D003 夹爪：Fin Ray 柔性二指为主

- 状态：**待确认**（P0-1）
- 决策：主方案 Fin Ray 柔性二指（TPU95A + 硅胶垫 + 本体力感知），Robotiq Hand-E 对照，2F-85 只作刚性 baseline。
- 参考：Yao et al., MMT 191 (2024) 105472；见 [gripper_finray.md](../02_design/gripper_finray.md)。
- 理由：轻、便宜、被动顺应、食品级/可清洗、适合豆腐；2F-85 太重/太强/太工业。
- 代价：Fin Ray 的 CBCM 假设刚性物体；豆腐双柔顺需要 MuJoCo 耦合/残差。

## D004 双场景：圆柱 + 方块

- 状态：已确认
- 决策：φ8×10 圆柱用于实验同构标定；30×30×20 方块用于抓取。
- 理由：圆柱有真实数据；方块接近食品场景。
- 风险：方块无实验数据，结果标为外推。

## D005 学习路线：GNN 代理 + MPC + 残差 RL

- 状态：已确认
- 决策：先用 MPC/阻抗保底；GNN 代理加速 rollout；残差 RL 以豆腐参数/接触状态为条件，输出有界修正。
- 理由：安全、可解释、可回退；避免端到端 RL 在软体抓取上样本效率低。
- 风险：代理误差累积；必须全物理复核。

## D006 依赖安装

- 状态：已执行
- 决策：在 `Tofu Grab-Sim` 安装 pandas/scipy/matplotlib/pyyaml/pytest/pyarrow/tqdm/rich/pydantic；PyTorch 等到 P4 再装。
- 理由：P0 数据审计需要；避免一次装太多。

## D007 数据符号与单位

- 状态：**已确认 B（内部压缩为负）**
- 论文位置：PDF 第 4 页 §2 `S = F/(Aλ)`；第 4 页 Eq. (7) `S := 2∂ψ/∂C`；第 11 页 Fig. 9；第 16 页负峰值 -3.74/-18.91/-42.84 kPa。
- 现状：原始 `Normal force` 在压缩时为正；论文图用负号。公式本身不加负号，符号由 F 决定。
- 决定：内部“压缩为负”，`S = -F/(Aλ)`；所有拟合/绘图/阈值统一负值，不再翻转。详见 [sign_convention.md](../03_data/sign_convention.md)。

## D008 离群曲线

- 状态：待 P0 评审
- 现状：12 条曲线峰值 abs(P) > 同类中位数 3×，最大 15×；不直接删除，先标记。
- 待确认：拟合时排除 / 稳健损失 / 保留并做敏感性分析。

## D009 paper108 子集

- 状态：已还原
- 结论：论文 108 = **77 条训练（run_*.py 的 files_3）+ 31 条测试**；Zenodo 123 条中 15 条训练文件未被使用。
- 实现：`docs/03_data/paper108_manifest.csv`；`discover_curves(..., manifest=...)` 过滤；原始文件不删除。
- 校验：每个 tofu 36 条（26/25/26 train + 10/11/10 test）。

## P0 待确认问题

1. 离群曲线：排除、稳健损失，还是保留做敏感性分析？（D1，默认稳健 + 敏感性）
2. 符号约定：内部压缩为正，还是统一成论文的负号？（D2，等你看论文位置）
3. 平滑：复刻论文 Gaussian（8/3/3 样本），还是 Savitzky–Golay？（D3，默认论文 Gaussian）
4. 速率：用实测加载速率，还是继续用 20/40/60 标称标签？（D4，默认实测）


## D010 MuJoCo 材料：iCANN-FEM，不是 SVK

- 状态：已确认（A 路线）
- 论文没有用 Saint Venant–Kirchhoff；SVK 只是 MuJoCo flex 原生本构，不能称为论文复刻。
- 决定：每个 tet 用论文 iCANN 计算 PK2，组装节点力写入 `qfrc_applied`；MuJoCo 只负责接触/机器人。
- 当前：本构核与论文原版逐步 diff=0；30% 接触压缩路径 `contact30_path.py` 通过（C11=C22=1，C33=0.49，顶部穿透≈5.7e-12 m）。
- 参考：`docs/02_design/icann_fem.md`。


## D011 P1 渲染：MuJoCo 原生 + PyVista PBR/应力云图

- 状态：已执行
- 决策：MuJoCo 原生 viewer 用暖白材质、三豆腐三色、隐藏透明腔壁（保留碰撞）；离线 PBR/应力云图用 PyVista（VTK PBR + SSAO）。
- 理由：MuJoCo flex 无逐顶点颜色；PyVista 可直接读 FEM 表面和 S33，做 PBR + colorbar。
- 3DGS：暂不作为 P1 物理渲染；3DGS 是外观重建，不直接给应力场。若要 3DGS，只能做外观层，需单独训练。
- 验收：`artifacts/render/pbr_{silken,firm,extrafirm}/combined_030.png`、`combined.gif`。

## D012 三豆腐与腔体视觉

- 状态：已执行
- 决策：三种豆腐分别渲染，颜色 silken 浅奶油、firm 米黄、extrafirm 深米色；透明 16 块碰撞腔壁默认隐藏（`--show-chamber` 才显示）。
- 理由：腔壁是碰撞几何，不应作为豆腐周围的透明多面柱体出现在画面里；保留碰撞、隐藏视觉。
- 验收：viewer 中无透明柱体；三套渲染的 S33 色标和 C33 一致。


## D013 P1 渲染验收口径 / P2 渲染补齐

- 状态：已确认
- P1：接受 PyVista PBR + S33 colorbar 作为渲染验收；约束压缩均匀场，S33 接近单色是物理结果。
- P2：必须补齐 Blender 或 3DGS 外观层；应力云图必须做**接触/边缘应力场**，不能只给均匀场。
- 工程质量基线：日志（JSONL）、知识库、交付完整度（脚本+配置+日志+渲染+验收单+复现命令）贯穿 P0–P5。
- 参考：`docs/01_requirements/engineering_baseline.md`、`docs/01_requirements/p1_render_acceptance.md`。


## D014 渲染架构：内置 viewer 只做调试，PBR/3DGS 走独立层

- 状态：已确认
- `mujoco.viewer` 只做物理/接触/形变调试，支持材质/纹理但不支持完整 PBR/SSAO/3DGS。
- P1 渲染验收用 PyVista PBR + S33；P2 做自定义集成 viewer（MuJoCo 物理 + PyVista/3DGS 外观）。
- 3DGS 不能直接作为 MuJoCo geom/material；只能作为外观层，由自定义渲染器合成。
- 物理分工：iCANN-FEM 算本构/应力；MuJoCo 算碰撞/接触/刚体；viewer 不是物理来源。
- 参考：`docs/02_design/rendering_architecture.md`。
