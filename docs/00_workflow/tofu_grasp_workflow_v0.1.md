# 豆腐抓取 MuJoCo 仿真 · 技术路线 v0.1

> 状态：**讨论稿，等待确认**。阶段、门禁、算法选型都可以直接改。
>
> 依据：Boes, Simon, Holthusen, Kuhl, *The mechanics and physics of tofu*, J. Mech. Phys. Solids 213 (2026) 106632；数据：Zenodo [10.5281/zenodo.16993236](https://doi.org/10.5281/zenodo.16993236)。

## 0. 一句话目标

在 MuJoCo 中建立 **silken / firm / extrafirm 三类豆腐** 的可标定软体模型，完成 **平行夹爪受力夹取** 与 **机械臂力控抓取** 仿真；再用仿真数据训练 **神经代理模型 + 抓取策略**，最后回到全物理 MuJoCo 中闭环重跑完整 pick-and-place，并给出可复现的工程与文档。

## 1. 总览图（Mermaid，可直接改文字）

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
    B1["本构前向<br/>应力 + 切线刚度"] --> B2["等效映射<br/>E(rate) / 阻尼 / 摩擦 / 失效"]
    B2 --> B3["网格<br/>圆柱 φ8×10 + 方块 30³"]
    B3 --> B4["MuJoCo flex 标定"]
    B4 --> B5["同构校验<br/>约束压缩 → 自由压缩/压痕"]
  end

  subgraph S2["P2 豆腐夹取 ①"]
    C1["夹爪建模"] --> C2["抓取场景"]
    C2 --> C3["加载协议"]
    C3 --> C4["参数扫描<br/>力×速度×位置×摩擦"]
    C4 --> C5["失效判据<br/>滑移/跌落/塑性/破裂"]
  end

  subgraph S3["P3 机械臂力控 ②"]
    D1["Panda + 2F-85"] --> D2["技能序列<br/>接近-对中-闭合-提升-放置"]
    D2 --> D3["阻抗 + 夹持力闭环"]
    D3 --> D4["滑移感知"]
    D4 --> D5["基线对比<br/>恒力/斜坡/阻抗/MPC"]
  end

  subgraph S4["P4 代理与策略 ③"]
    E1["数据集"] --> E2["神经代理<br/>GNN/MLP · SoMA 式"]
    E2 --> E3["策略学习<br/>残差 RL / 力规划"]
    E3 --> E4["训练 + 蒸馏 + ONNX"]
    E4 --> E5["速度-精度评估"]
  end

  subgraph S5["P5 闭环与发布"]
    F1["代理 MPC/策略 → 全物理复核"] --> F2["三类豆腐 pick-place"]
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
  G1{{"G1 R²≥0.80 / 峰值力≤15%"}}
  G2{{"G2 三类安全力窗口"}}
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

## 2. 阶段、产出与门禁

<table align="center">
<thead>
<tr>
<th align="center">阶段</th>
<th align="center">核心问题</th>
<th align="center">主要工作</th>
<th align="center">关键产出</th>
<th align="center">门禁</th>
</tr>
</thead>
<tbody>
<tr>
<td align="center"><strong>P0 基线与数据</strong></td>
<td align="center">论文到底给了什么？数据能否复现？</td>
<td align="center">108 条曲线审计；λ/P 重算；iCANN 权重 → 参数表；划分 train/val/test</td>
<td align="center"><code>data_card.md</code>、<code>params.json</code>、数据字典</td>
<td align="center">G0：参数与论文一致、曲线可重绘</td>
</tr>
<tr>
<td align="center"><strong>P1 本构 → MuJoCo</strong></td>
<td align="center">论文的 ψ_eq/ψ_neq/φ 如何变成 MuJoCo 参数？</td>
<td align="center">本构前向 + 数值切线；等效 E(rate)/阻尼/摩擦/失效；圆柱与方块 tet 网格；flex 标定</td>
<td align="center"><code>tofu_params.yaml</code>、标定报告、三条校验曲线</td>
<td align="center">G1：R²≥0.80，峰值力误差≤15%</td>
</tr>
<tr>
<td align="center"><strong>P2 豆腐夹取 ①</strong></td>
<td align="center">三类豆腐在什么力下会滑、会破？</td>
<td align="center">平行夹爪；位移/力斜坡/恒力；夹持力×速度×位置×摩擦扫描；失效判据</td>
<td align="center"><code>grasp_dataset</code>、安全力窗口图</td>
<td align="center">G2：三类豆腐各有可复现安全窗口</td>
</tr>
<tr>
<td align="center"><strong>P3 机械臂力控 ②</strong></td>
<td align="center">机械臂怎样快速、稳、准地夹起来？</td>
<td align="center">Panda + 2F-85；接近-对中-闭合-提升-搬运-放置；阻抗 + 夹持力闭环；滑移检测</td>
<td align="center"><code>controller</code>、baseline 指标</td>
<td align="center">G3：成功率≥90%，峰值力≤阈值</td>
</tr>
<tr>
<td align="center"><strong>P4 代理与策略 ③</strong></td>
<td align="center">用什么模型把仿真加速到可闭环？</td>
<td align="center">P2/P3 数据训练 GNN/MLP 代理；残差 RL / 抓取力规划；蒸馏与 ONNX</td>
<td align="center"><code>model_card</code>、<code>surrogate.onnx</code>、速度报告</td>
<td align="center">G4：代理误差≤5%，推理≥100 Hz</td>
</tr>
<tr>
<td align="center"><strong>P5 闭环与发布</strong></td>
<td align="center">学到的模型真能提升抓取吗？</td>
<td align="center">代理 MPC/策略闭环；全物理 MuJoCo 复核；三类豆腐 pick-place；工程化与文档</td>
<td align="center">v1.0 仓库、报告、图表、demo</td>
<td align="center">G5：指标达标且可复现</td>
</tr>
</tbody>
</table>

## 3. 三条数据流

1. **物理标定流**：论文/Zenodo → 参数表 → MuJoCo flex 参数 → 同构压缩校验 → 自由压缩/压痕外推。
2. **仿真数据流**：P2 夹取扫描 + P3 机械臂轨迹 → 数据集（状态、动作、接触力、滑移、破损标签）→ P4 训练。
3. **学习闭环流**：P4 代理/策略 → P3 控制器 / P5 闭环 → 全物理复核 → 误差与失败样本回流 P4。

## 4. 关键设计选择（先讲清楚"为什么"）

### 4.1 为什么先用 MuJoCo 原生 flex，而不是一上来自研 FEM

- MuJoCo flex 自带四面体/网格、接触、摩擦、被动力，能最快把"夹取"跑通，且与机械臂同一时间步耦合。
- 论文的 iCANN 是**孔隙粘弹**本构，flex 本身不表达孔压与率相关松弛；因此 P1 先用**等效粘弹参数**标定，把误差压到可接受范围。
- 若 G1 达不到（尤其松弛段和率相关），再在 P1 增加"自研 passive force / 外部 FEM 耦合"备选，而不是一开始就背上大工程。

### 4.2 为什么先在"约束压缩"下标定

论文实验是**侧向约束的约束压缩**（rheometer 圆柱腔），边界条件与自由压缩/压痕不同。先在相同边界下复现曲线，才能把"本构误差"和"边界条件误差"分开；然后再用自由压缩/压痕验证外推能力。

### 4.3 为什么是"圆柱 + 方块"双几何

- **圆柱 φ8×10**：与论文试样同构，用于标定与验证。
- **方块 30×30×20**：更接近食品抓取场景，用于夹取与机械臂任务。
- 两者共享同一套材料参数，避免"为抓取另调一套参数"导致不可比。

### 4.4 为什么控制先阻抗/力控，后学习

- 阻抗 + 夹持力闭环是可解释、可调、可保底的 baseline；先保证不捏碎、不滑落。
- 学习只解决"力该给多少、什么时候给"的残差/规划问题；最终仍在全物理 MuJoCo 中验证，避免代理模型自嗨。
- SoMA 的价值在**速度**：代理 rollout 用于 MPC/策略迭代，而不是替代最终物理验证。

### 4.5 评价指标

- 物理保真：R²、RMSE、峰值力误差、松弛段误差。
- 抓取：成功率、滑移量、跌落率、塑性/破损率、峰值接触力、完成时间。
- 学习：代理单步/rollout 误差、推理频率、相对全物理加速比、跨三类豆腐泛化。

## 5. 待确认（Q1–Q5）

<table align="center">
<thead>
<tr>
<th align="center">编号</th>
<th align="center">问题</th>
<th align="center">默认建议</th>
</tr>
</thead>
<tbody>
<tr>
<td align="center">Q1</td>
<td align="center">机械臂/夹爪型号？</td>
<td align="center">Franka Panda + Robotiq 2F-85；没有模型则先用简化 6-DOF + 平行夹爪</td>
</tr>
<tr>
<td align="center">Q2</td>
<td align="center">豆腐几何与场景？</td>
<td align="center">圆柱 φ8×10（标定）+ 方块 30×30×20（抓取）双场景</td>
</tr>
<tr>
<td align="center">Q3</td>
<td align="center">学习路线？</td>
<td align="center">神经代理加速 + 阻抗/MPC 保底 + 残差 RL 提升；不直接端到端 RL</td>
</tr>
<tr>
<td align="center">Q4</td>
<td align="center">依赖安装？</td>
<td align="center">允许把 PyTorch/SciPy/Matplotlib 装进 <code>Tofu Grab-Sim</code>（需要一次提权），或装到项目内 <code>.pkgs</code></td>
</tr>
<tr>
<td align="center">Q5</td>
<td align="center">论文模型使用深度？</td>
<td align="center">提取论文参数 + NumPy/PyTorch 重实现前向 + 标定；不重训 JAX iCANN（除非 G1 不达标）</td>
</tr>
</tbody>
</table>

## 6. 如何编辑这张图

<table align="center">
<thead>
<tr>
<th align="center">文件</th>
<th align="center">用途</th>
<th align="center">编辑方式</th>
</tr>
</thead>
<tbody>
<tr>
<td align="center"><code>tofu_grasp_workflow_v0.1.drawio</code></td>
<td align="center">可视化拖拽编辑</td>
<td align="center">draw.io / diagrams.net / VS Code Draw.io Integration</td>
</tr>
<tr>
<td align="center"><code>tofu_grasp_workflow_v0.1.md</code></td>
<td align="center">文字版（本文件）</td>
<td align="center">直接改 Mermaid 代码；GitHub、Typora、VS Code 预览</td>
</tr>
<tr>
<td align="center"><code>tofu_grasp_workflow_v0.1.svg</code></td>
<td align="center">矢量预览/插入文档</td>
<td align="center">Inkscape / Illustrator / 浏览器</td>
</tr>
<tr>
<td align="center"><code>tofu_grasp_workflow_v0.1.png</code></td>
<td align="center">快速查看/汇报</td>
<td align="center">只读预览</td>
</tr>
<tr>
<td align="center"><code>preview.html</code></td>
<td align="center">浏览器全屏预览</td>
<td align="center">双击打开</td>
</tr>
</tbody>
</table>

改 SVG 的源在 `tools/render_workflow.py` 顶部的 `LANES` / `INPUTS` / `RISKS` / `QUESTIONS`；改完运行：

```bash
python tools/render_workflow.py
```

## 7. 版本记录

- **v0.1（2026-11-27）**：首版讨论稿。完成论文/Zenodo 初读，确定 P0–P5 阶段、6 个门禁、双几何与"物理 baseline + 神经代理加速"路线。
