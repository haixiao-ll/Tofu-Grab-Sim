# SoMA / PhysTwin 代码扫描笔记

## SoMA

路径：`E:\pycharm-workspase\SoMA`

核心不是“普通 GNN”，而是 **MeshGraphNet**：

- `mmgs/models/backbones/meshgraphnet_embodied.py`
- `MeshGraphNetHieEmbodied`：
  - 4 层 encoder，embed_dim=128；
  - 节点输入：anchor acceleration、velocity、attr；
  - 边输入：相对方向 `delta_pos/|delta_pos|` + 长度比 `|delta_pos|/|delta_tem|`；
  - 消息传递：edge MLP → sum → node MLP；
  - 输出：加速度/下一状态；
- 训练是两阶段：
  - Stage 1：粗 Gaussian 动力学，时间步 `k*dt`；
  - Stage 2：帧级局部动力学；
- 数据结构：DGL 图 + Gaussian splats；
- 没有 FEM/接触求解器，物理由数据 + 网络学习。

SoMA 的 GNN 比我们之前的 3 层力代理复杂得多：
- 有 anchor/template/prev/cur 多帧状态；
- 有 pin mask、external force；
- 预测加速度，不是直接回归节点力；
- 边特征用长度比和方向，旋转/尺度更稳。

## PhysTwin

路径：`E:\pycharm-workspase\PhysTwin-windows_setup`

- `qqtt/model/diff_simulator/spring_mass_warp.py`
- 弹簧-质点 + 控制点；
- 物体点和控制点在同一弹簧图；
- 控制点拖拽，弹簧力驱动物体；
- 没有夹爪碰撞；
- 3DGS 渲染。

## 我们的差距

之前的 GNN：
- 只回归 iCANN 节点力；
- 3 层消息传递；
- 没有多帧 anchor、没有加速度监督、没有 pin mask、没有 external force；
- 不是 SoMA 的 MeshGraphNet。

## 下一步

按 SoMA 的 MeshGraphNet 改：

1. 节点特征：anchor acceleration、velocity、位置/材质 attr；
2. 边特征：当前相对方向 + rest 长度比；
3. 输出：加速度；
4. 加入 iCANN 物理损失：`||f_icann - m*a||`；
5. 控制点/夹爪作为 external force/pin 特征；
6. 训练/rollout，最后用 Gaussian splats 渲染。

PhysTwin 的控制点思路作为接触/夹持输入；
SoMA 的 MeshGraphNet 作为动力学主干；
iCANN 作为物理约束。
