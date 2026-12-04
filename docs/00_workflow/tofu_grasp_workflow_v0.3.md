# 豆腐抓取 MuJoCo 仿真 · 技术路线 v0.3

> 状态：**P1 已验收（iCANN-FEM 30% 接触压缩 + 三豆腐 PBR/应力渲染）**。P2 起继续按原路线推进。
>
> 依据：Boes, Simon, Holthusen, Kuhl, *The mechanics and physics of tofu*, J. Mech. Phys. Solids 213 (2026) 106632；数据：Zenodo [10.5281/zenodo.16993236](https://doi.org/10.5281/zenodo.16993236)。

## 0. 一句话目标

在 MuJoCo 中建立 **silken / firm / extrafirm 三类豆腐** 的可标定软体模型，完成 **家用柔性夹爪受力夹取** 与 **Panda 机械臂力控抓取** 仿真；用仿真数据训练 **GNN 神经代理 + 抓取策略**，最后回到全物理 MuJoCo 闭环重跑完整 pick-and-place，并交付可复现的工程、中文文档与实验报告。

## 1. 总览图

```mermaid
flowchart TB
  subgraph IN["输入"]
    A["论文：iCANN 本构<br/>108 组约束压缩 · 3 类豆腐"]
    B["Zenodo 16993236<br/>原始曲线 + 预测 + 权重"]
    C["前期调研：SoMA / PhysTwin / PhysCoRe<br/>神经代理 · 力驱动 · 快速 rollout"]
  end

  subgraph S0["P0 基线与数据"]
    A1["数据审计"] --> A2["曲线解析<br/>λ=g/g0, P=F/(A0·λ)"]
    A2 --> A3["统一数据层<br/>Parquet + 数据字典"]
    A3 --> A4["参数复核<br/>ψ_eq/ψ_neq/φ"]
    A4 --> A5["协议与指标"]
  end

  subgraph S1["P1 本构 → MuJoCo"]
    B1["iCANN 本构核<br/>ψ_eq/ψ_neq/φ → PK2<br/>JAX 逐步 diff=0"] --> B2["iCANN-FEM<br/>逐 tet PK2 → 节点力 → qfrc<br/>MuJoCo flex 仅作碰撞代理"]
    B2 --> B3["30% 接触压缩<br/>C11=C22=1，C33=0.49<br/>穿透≈5.7e-12 m"]
    B3 --> B4["三豆腐<br/>silken/firm/extrafirm<br/>30 帧 finite"]
    B4 --> B5["PBR + S33 云图<br/>before/after + GIF"]
  end

  subgraph S2["P2 豆腐夹取 ①"]
    C1["Fin Ray 柔性指 + 硅胶垫 + 触觉<br/>Hand-E 对照"] --> C2["抓取场景"]
    C2 --> C3["加载协议"]
    C3 --> C4["参数扫描<br/>力×速度×位置×摩擦"]
    C4 --> C5["失效判据<br/>滑移/跌落/塑性/破裂"]
  end

  subgraph S3["P3 机械臂力控 ②"]
    D1["Panda + Fin Ray 主夹爪<br/>Hand-E / 2F-85 对照"] --> D2["技能序列<br/>接近-对中-闭合-提升-放置"]
    D2 --> D3["阻抗 + 夹持力闭环"]
    D3 --> D4["滑移感知"]
    D4 --> D5["基线对比<br/>恒力/斜坡/阻抗/MPC"]
  end

  subgraph S4["P4 代理与策略 ③"]
    E1["数据集"] --> E2["GNN 神经代理<br/>变形/接触力/滑移"]
    E2 --> E3["策略学习<br/>残差 RL / 力规划"]
    E3 --> E4["训练 + 蒸馏 + ONNX"]
    E4 --> E5["速度-精度评估"]
  end

  subgraph S5["P5 闭环与发布"]
    F1["代理 MPC/策略 → 全物理复核<br/>sim-to-sim"] --> F2["三类豆腐 pick-place"]
    F2 --> F3["baseline vs 学习"]
    F3 --> F4["工程化：测试/CI/文档"]
    F4 --> F5["v1.0 发布 + demo"]
  end

  A --> A1
  B --> A1
  C -.-> E2

  A5 --> B1
  B5 --> C1
  C5 --> D1
  D5 --> E1
  E5 --> F1

  C5 -.->|夹取数据| E1
  D5 -.->|控制/失败样本| E1
  E5 -.->|代理 / 策略| D3
  E5 -.->|加速推理| F1

  G0{{"G0 数据与参数可复现"}}
  G1{{"G1 30% 接触压缩 / 无穿透 / 三豆腐渲染"}}
  G2{{"G2 安全力窗口 + 夹爪对比 + P2 渲染"}}
  G3{{"G3 成功率≥90% / 力限"}}
  G4{{"G4 误差≤5% / ≥100 Hz"}}
  G5{{"G5 v1.0 可复现达标"}}
  A5 --- G0
  B5 --- G1
  C5 --- G2
  D5 --- G3
  E5 --- G4
  F5 --- G5
```

## 2. 验证层级（没有真机数据时）

```mermaid
flowchart LR
  V0["V0 实验锚点<br/>108 条约束压缩曲线"] --> V1["V1 本构参考<br/>iCANN 前向：方块/夹持虚拟真值"]
  V1 --> V2["V2 全物理<br/>MuJoCo flex + 接触 + 机械臂"]
  V2 -.-> V3["V3 真机<br/>厨房秤/相机协议（后续）"]
```

| 层级 | 是什么 | 能回答什么 | 不能回答什么 |
| --- | --- | --- | --- |
| **V0 实验锚点** | 论文 108 条曲线 + 测试集 | 材料参数是否可信；三类豆腐排序 | 抓取、方块几何 |
| **V1 本构参考** | 用论文参数跑 iCANN 前向，作为方块/夹持的“虚拟真值” | 同一本构在不同边界条件下的响应 | 不是独立实验数据；有模型偏差 |
| **V2 全物理** | 外部 iCANN-FEM + MuJoCo 接触/机械臂，不用代理 | 学习策略在全物理下是否仍成功；代理误差 | 不能冒充真机验证 |
| **V3 真机** | 未来厨房秤/相机/力传感器协议 | sim-to-real | 本期没有 |

> **“全物理复核”的准确定义**：把学习策略放回 MuJoCo 全物理场景（不用代理）做 **sim-to-sim 复核**，并用留出场景、独立数值参考和实验曲线排序做交叉检查。它不是真机验证，报告里必须写清楚。

## 3. 阶段、产出与门禁

| 阶段 | 核心问题 | 主要工作 | 关键产出 | 门禁 |
| --- | --- | --- | --- | --- |
| **P0 基线与数据** | 论文到底给了什么？数据能否复现？ | 108 条曲线审计；λ/P 重算；iCANN 权重 → 参数表；划分 train/val/test | `data_card.md`、`params.json`、数据字典 | G0：参数与论文一致、曲线可重绘 |
| **P1 本构 → MuJoCo** | 论文 iCANN 如何逐 tet 进入 MuJoCo？ | iCANN 核与 JAX diff=0；iCANN-FEM 节点力；30% 接触压缩；三豆腐 PBR/应力渲染 | `contact30_path.py`、`p1_final/`、标定报告 | G1：30% 压缩、无穿透、三豆腐渲染 |
| **P2 豆腐夹取 ①** | 三类豆腐在什么力下会滑、会破？ | Fin Ray 柔性夹爪 + Hand-E 对照；位移/力斜坡/恒力；力×速度×位置×摩擦扫描；失效判据；接触/边缘应力 + Blender/3DGS | `grasp_dataset`、P2 render | G2：安全窗口 + 夹爪对比 + 渲染补齐 |
| **P3 机械臂力控 ②** | 机械臂怎样快速、稳、准地夹起来？ | Panda + Fin Ray；接近-对中-闭合-提升-搬运-放置；阻抗 + 夹持力闭环；滑移检测 | `controller`、baseline 指标 | G3：成功率≥90%，峰值力≤阈值 |
| **P4 代理与策略 ③** | 用什么模型把仿真加速到可闭环？ | P2/P3 数据训练 GNN 代理；MPC 先用，残差 RL 后加；蒸馏与 ONNX | `model_card`、`surrogate.onnx`、速度报告 | G4：代理误差≤5%，推理≥100 Hz |
| **P5 闭环与发布** | 学到的模型真能提升抓取吗？ | 代理 MPC/策略闭环；全物理复核；三类豆腐 pick-place；工程化与文档 | v1.0 仓库、报告、图表、demo | G5：指标达标且可复现 |

## 4. 夹爪：为什么不是 2F-85

| 夹爪 | 重量/行程/力 | 家用适配 | 结论 |
| --- | --- | --- | --- |
| **Robotiq 2F-85** | 约 0.9 kg / 85 mm / 20–235 N | 重、力大、工业铝件、无食品级/触觉，价格高 | **不作主方案**，只作“刚性高力 baseline” |
| **Robotiq Hand-E** | 约 0.5 kg / 50 mm / 20–185 N | 更紧凑，但仍偏工业；可换软指尖 + 限流 | **商品化对照** |
| **Fin Ray 柔性二指** | 0.3–0.5 kg / 40–80 mm / 0.1–20 N（设计值） | 轻、便宜、被动顺应、接触面积大、可清洗 | **主方案** |
| 多指灵巧手（1X NEO、Figure 03 类） | 25 DOF / 触觉 /  proprietary | 家用方向正确，但不可采购、难仿真、控制复杂 | **远期接口**，本期不展开 |

家用机器人对夹爪的要求不是“力越大越好”，而是：

- **轻**（末端负载小）、**便宜**（可量产）、**安全**（和人共处）；
- **低力分辨**（0.1–20 N）、**被动顺应**（不靠精确对位）；
- **食品级/可清洗**、**有触觉**（滑移检测）；
- **安静**、**易维护**。

Fin Ray 效应夹爪的指骨在接触物体时被动弯曲，形成包络，天然适合豆腐、面包、水果这类易碎/不规则物体；3D 打印 TPU + 食品级硅胶垫，成本低、可替换。仿真里把它参数化为“多段柔性指 + 软接触垫 + 指尖力/触觉”，比 25 DOF 灵巧手更适合当前项目，也保留升级接口。

**P2 的夹爪消融**：Fin Ray vs Hand-E vs 刚性平行夹爪，统一比较安全力窗口、滑移、破损、速度。这既能回答“家用夹爪是否值得”，也能成为论文/报告的实验亮点。

参考：[1X NEO 25-DOF 触觉手](https://johnkoetsier.com/neos-amazing-new-hands/)、[Figure 03 Hand](https://www.roboatlas.ai/de-DE/products/figure-ai-figure-03-hand)、[Robotiq Hand-E 产品页](https://blog.robotiq.com/hubfs/Hand-E_Adaptive_Gripper_ProductSheet_EN_2024-11_WEB.pdf)。

### 4.1 主参考：Yao et al. (2024)

用户提供的 Fin Ray 论文已确认作为主参考：Jiaqiang Yao et al., *Design optimization of soft robotic fingers biologically inspired by the fin ray effect with intrinsic force sensing*, **Mechanism and Machine Theory** 191 (2024) 105472。

它给了我们四样东西：

1. **几何/材料**：TPU95A，E≈26 MPa；纵向梁 35 mm×6 段；横梁 25.5/12.8 mm；T1=2 mm、T2=1 mm；W=20 mm；顶角 21°；优化后 T2=1.5 mm、顶角 17.8°。
2. **CBCM 闭式静力学**：大变形梁离散 + 几何接触约束 + 最小应变能；对 FEA 轮廓误差 ≤1.28%、力误差 ≤2.44%。
3. **本体受力感知**：不装指尖力传感器，用驱动位移/变形反算接触力；实验误差 0.083 N / 9.84%。
4. **实验协议**：Ø20/Ø30 圆柱、25 mm 立方体；0–10 N 力传感器、3D 相机；每组 3 次。

我们在 P2 先复现它的**刚性圆柱/立方体**，确认夹爪模型，再换豆腐；豆腐的“双柔顺”作为单独实验，不与论文的刚性假设混为一谈。详见 [gripper_finray.md](../02_design/gripper_finray.md)。

### 4.2 为真机数据预留的接口

现在没有真机数据，但以后要接 Panda + Fin Ray + 豆腐实体，所以从 P0 起就留好：

- `Gripper` / `ForceObserver` / `DatasetSource` 三个协议，仿真和真机同接口；
- `configs/hardware/panda_finray.yaml` 存几何、电机、传感器、标定 ID；
- 真机数据 schema 固定：`time, source, tofu_type, water_content, specimen_size, actuator_pos, actuator_current, finger_markers, contact_force, contact_force_est, object_pose, calibration_id`；
- `real2sim/calibration.py` 只做“读数据 → 拟合 E/几何/摩擦/零位 → 写参数卡”，不改仿真主循环；
- 所有数据带 `source=sim|real`，报告里自动分栏，避免把 sim-to-sim 写成真机验证。

这样以后拿到真机数据，不需要重写项目，只需要补一个 `RealGripper` 适配器和标定文件。

## 5. 方块场景没有实验数据，怎么解决

核心判断：**材料本构是几何无关的，方块不是“新材料”，而是新边值问题**。圆柱约束压缩标定出的 `ψ_eq/ψ_neq/φ` 可以直接用于方块；但方块自由边界会引入剪切/拉伸，而论文实验以约束压缩为主，剪切参数的可辨识性较弱，所以方块结果必须标为**外推**。

具体做法：

1. **不重新拟合方块**：方块沿用圆柱标定的同一套材料参数，避免“为抓取另调一套”导致不可比。
2. **同构先验**：先做“方块在约束压缩腔”的仿真（同边界、不同截面），与圆柱对比，隔离几何效应。
3. **iCANN 前向作虚拟参考**：用论文参数在方块自由压缩/压痕/双指夹持边界下算应力-位移，作为 V1 参考；让 iCANN-FEM 同时逼近圆柱实验和方块 V1，而不是只拟合圆柱。
4. **网格/边界收敛**：tet 网格细化、接触刚度/摩擦敏感性、能量一致性检查；确保方块响应不是网格假象。
5. **文献锚点**：论文引用的 tofu 拉伸/压缩刚度 26.4/27.5 kPa、储能模量 5.7/11.0 kPa 作为量级边界。
6. **不确定性传播**：对材料参数做 bootstrap/集合，跑一组方块抓取，报告成功率和力的分布，而不是单点值。
7. **排序验证**：至少验证 silken < firm < extrafirm 的峰值力排序与论文一致；排序比绝对值更稳健。
8. **未来低成本真机验证**：30 mm 豆腐方块、厨房秤 + 游标卡尺 + 手机慢动作，三类 × 5 次，先做自由压缩；这项列入 V3，不冒充本期结果。

报告里把结果分成两栏：**“实验锚定（圆柱）”** 和 **“外推预测（方块/夹持）”**，不混在一起。

## 6. 工程质量基线（P0 就建，不最后补）

```text
tofu-grab-sim/
├─ README.md / LICENSE / CHANGELOG.md
├─ pyproject.toml / requirements/ / environment.yml
├─ configs/                 # YAML：材料、场景、控制器、训练
├─ src/tofu_sim/
│  ├─ core/                 # 类型、注册表、日志、随机种子、路径
│  ├─ data/                 # Zenodo 解析、数据集、划分
│  ├─ material/             # iCANN 前向、标定、参数卡
│  ├─ assets/               # MJCF、网格、夹爪
│  ├─ envs/                 # MuJoCo 环境封装
│  ├─ robots/               # Panda / 夹爪适配器
│  ├─ controllers/          # 阻抗、力控、MPC
│  ├─ learning/             # GNN 代理、RL、ONNX
│  └─ eval/                 # 指标、报告、可视化
├─ scripts/                 # CLI 入口
├─ tests/                   # unit / integration / golden
├─ docs/                    # 中文文档：架构、数据卡、模型卡、复现
└─ artifacts/               # 输出（gitignore）
```

| 维度 | 具体做法 |
| --- | --- |
| **可读性** | 类型注解 + 中文物理注释 + 英文标识符；单文件 < 400 行；公式写在 docstring |
| **可扩展** | `MaterialModel` / `Gripper` / `Controller` / `Surrogate` 抽象接口 + 注册表；新豆腐/新夹爪只加配置和适配器 |
| **可移植** | 配置化、`pathlib` 相对路径、CPU/GPU 回退、headless 渲染、版本锁定；不依赖 JAX |
| **可靠性** | 固定种子、配置校验、pytest + CI、黄金曲线回归、断点续跑、明确异常 |
| **可维护** | ruff/black/mypy、pre-commit、ADR、CHANGELOG、语义化版本 |
| **日志** | 每次运行写 JSONL：配置、残差、接触数、`finite`、NaN 来源；`scripts/inspect_run_log.py --latest` 一键检查 |
| **知识库** | 失败模式/根因/修复/日志链接写入 `docs/07_debug/knowledge_base.md`；先看日志再改代码 |
| **交付完整度** | 每个 P 阶段必须有：配置 + 脚本 + 日志 + 渲染/图 + 验收单 + 复现命令；不允许只留截图或口头结果 |
| **可复现** | 配置哈希、数据/模型版本、日志、artifacts 目录、一键复现脚本 |

原则：**先 MVP（P0–P2 单类豆腐 + 单夹爪跑通），再逐步加代理/RL**；不先造框架。

## 7. 当前方案（Q1–Q5）

| 编号 | 决策 |
| --- | --- |
| Q1 | Panda 已确认；主夹爪建议 Fin Ray 柔性二指（待确认），Hand-E 对照，2F-85 只作刚性 baseline |
| Q2 | 双场景：φ8×10 圆柱（标定）+ 30×30×20 方块（抓取） |
| Q3 | GNN 代理加速；先 MPC，后加自研残差 RL |
| Q4 | 允许安装 PyTorch/SciPy/Matplotlib 到 `Tofu Grab-Sim` |
| Q5 | 提取论文参数 + NumPy/PyTorch 重实现前向 + MuJoCo 标定；不重训 JAX |

## 8. P0 开始前需要确认

| 编号 | 问题 | 默认建议 |
| --- | --- | --- |
| P0-1 | 夹爪主方案是否就定 Fin Ray + Hand-E 对照？ | 是；2F-85 只作 rigid baseline |
| P0-2 | 数据范围：只解析 108 条曲线 + pkl 权重，还是也运行 JAX 代码？ | 只解析；JAX 代码仅作参考，不运行 |
| P0-3 | 标定目标：先 3 类 × 60%/s 代表曲线，还是全 108 条？ | 先 3 类 × 3 速率代表曲线跑通，再全量回归 |
| P0-4 | 方块外推是否接受“iCANN 前向 + 文献锚点 + 排序验证”这套 V1 方案？ | 是；报告单列外推 |
| P0-5 | 代码托管/CI：本地 git + GitHub Actions，还是只本地？ | 本地 git + GitHub Actions（无远端也能跑） |

## 9. 如何编辑

| 文件 | 用途 |
| --- | --- |
| `tofu_grasp_workflow_v0.3.drawio` | draw.io 拖拽编辑 |
| `tofu_grasp_workflow_v0.3.md` | 本文件，Mermaid 文字编辑 |
| `tofu_grasp_workflow_v0.3.svg` | 矢量预览 |
| `tofu_grasp_workflow_v0.3.png` | 位图预览 |
| `tools/render_workflow.py` | SVG/drawio 源（改布局/文字） |
| `tools/render_workflow_png.py` | PNG 渲染（Pillow） |

```bash
python tools/render_workflow.py       # 重新生成 SVG + drawio
python tools/render_workflow_png.py   # 重新生成 PNG
```

## 10. 版本记录

- **v0.2（2026-11-27）**：夹爪改为 Fin Ray 主 + Hand-E 对照；增加 V0–V3 验证层级、方块外推策略、工程质量基线；确认 Q1–Q5。
- **v0.1（2026-11-27）**：首版讨论稿，P0–P5 阶段与 6 个门禁。
