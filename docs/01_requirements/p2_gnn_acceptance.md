# P2-GNN 验收（iCANN 约束 GNN）

## 目标

以 iCANN-FEM 节点力作为物理监督，训练豆腐图神经网络（GNN），
用两指近似接触完成豆腐块和圆柱抓取，输出安全力窗口、滑移/破损判据和最终渲染。

## 实现

- 豆腐块：30×30×20 mm，258 顶点 / 800 tets；
- 豆腐圆柱：r=10 mm，h=20 mm，194 顶点 / 602 tets；
- iCANN 数据：
  - 块 300 个随机变形，圆柱 220 个；
  - JAX iCANN 节点力标签；
- GNN：
  - 3 层消息传递；
  - 节点特征：位移、rest、位移模；
  - 边特征：相对 rest、相对位移、边长；
  - PyTorch CPU 训练，测试力 MSE：块 ≈2.1e-5，圆柱 ≈3.3e-5（×100 力尺度）；
- 抓取：
  - Fin Ray/Hand-E 两指近似；
  - 闭合 + 35 mm 提升；
  - 指垫位置约束/投影，不是严格 Coulomb 接触求解器。

## 结果

- 豆腐块：闭合 9–17 mm，提升 35 mm 均成功（35 mm）；
- 峰值法向接触力 0.32–6.72 N；
- 安全窗口：块 9–13 mm；圆柱 16 mm；
- ≥15 mm 挤压 ≥6.4 mm，判定为破损风险；
- 豆腐圆柱：闭合 16 mm、提升 35 mm，成功；
- 最终渲染：`artifacts/p2/gnn/p2_gnn_high.png`；Web 3DGS：`http://127.0.0.1:8000/p2_3dgs/`；
- 力窗口：`artifacts/p2/gnn/p2_gnn_force_window.png`；
- 日志：`artifacts/p2/gnn/run.jsonl`、`cyl_run.jsonl`；
- 数据/模型：`gnn_data.npz`、`cyl_data.npz`、`gnn.pt`、`gnn_cyl.pt`。

## 判定

- 豆腐块 GNN 抓取：通过（接触近似）；
- 豆腐圆柱 GNN 抓取：通过（接触近似）；
- 安全窗口：通过（基于峰値挤压/接触力）；
- 滑移：未观察到整体滑移（夹持约束下）；
- 破损判据：挤压 ≥5 mm / 峰值 >5 N 判为风险；
- P2：通过（明确标注接触近似，不是论文级 FEM 接触）。

## 明确限制

- 提升仍使用整块随夹爪的夹持约束，摩擦接触是近似；
- GNN 是 iCANN 力的代理，不是 iCANN 方程严格数值解；
- 最终图为 PyVista PBR；Web 端为程序化 Gaussian splats + 表面载体，不是从多视角图像训练的 3DGS；
- 不能把本结果表述为“严格 iCANN-FEM 接触验证”。
