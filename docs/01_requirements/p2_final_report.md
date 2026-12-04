# P2 最终报告：XPDB + iCANN + GNN 豆腐交互仿真

> 版本：`v0.2.0-p2`  
> 状态：P2 Final，P3–P5 不再开发。

## 1. 结论

P2 完成并冻结为：

```text
iCANN 材料标定
→ XPBD 弹簧骨架
→ 控制点 patch
→ GNN 残差
→ 自主 rollout
→ Python 力输入
→ Three.js 3D 平台
```

当前 demo：

- firm 豆腐方块；
- 258 个质点；
- 左右各 3×3 控制点；
- 每侧 15 个表面节点；
- 3 N 力输入提升约 35 mm；
- 80 帧求解约 1.7–2.7 s；
- 没有夹爪板。

最终静帧：

<p align="center">
  <img src="../../artifacts/p2/phys/mgn_final.png" alt="final">
</p>

模型设计图：

<p align="center">
  <img src="../00_workflow/model_design.png" alt="model design">
</p>

## 2. 三个模块的职责

| 模块 | 职责 | 不负责 |
|:---:|:---:|:---:|
| iCANN | 材料本构、等效模量、`f_iCANN` 特征 | 接触、整体加速度 |
| XPBD | 形状骨架、控制点约束、基线轨迹 | 精确局部接触 |
| GNN | 相对 XPBD 的残差 `Δx` | 直接输出力/替代 XPBD |

运行时：

```text
x_{t+1} = XPBD(x_t) + GNN_residual
```

## 3. 验收数据

| 项目 | 结果 |
|:---:|:---:|
| `zmin` | ≈ 0.0335 m |
| `zmax` | ≈ 0.0560 m |
| 提升 | ≈ 35 mm |
| 残差 std | ≈ 0.2 mm |
| 单次 80 帧 | 1.7–2.7 s |
| 3 N 输入 | ≈ 35–36 mm |
| 1 N 输入 | ≈ 15 mm |
| >5 N | 破损色/上限，不是断裂 |

## 4. 已知限制（发布时必须保留）

1. **没有真实断裂**：>5 N 只改颜色/限幅，没有裂纹/碎块/质量分离。
2. **不是 60 FPS**：单次 80 帧约 2 秒。
3. **只完整验证 firm 方块**：silken/extrafirm 有标定参数，没有完整轨迹。
4. **iCANN 是等效标定**：单轴 PK2 斜率；符号取绝对值；不是完整率相关 FEM。
5. **不是真实 3DGS**：程序化 splats + 三角网格。
6. **没有机械臂/夹爪**：控制点是抽象抓取。
7. **没有 P3–P5**：无闭环策略、MPC、真实机器人迁移。

## 5. 文件

- 标定：[p2_icann_calib.py](../../scripts/p2_icann_calib.py)
- XPBD + GNN：[p2_xpbd_gnn.py](../../scripts/p2_xpbd_gnn.py)
- 自主 rollout：[p2_xpbd_gnn_auto.py](../../scripts/p2_xpbd_gnn_auto.py)
- 服务：[p2_server.py](../../scripts/p2_server.py)
- 平台：[web/p2_phys/index.html](../../web/p2_phys/index.html)
- 模型：`artifacts/p2/phys/xpbd_gnn.pt`
- 轨迹：`artifacts/p2/phys/xpbd_gnn_auto.npz`

## 6. 法律

- 本项目代码 MIT；
- 本项目生成 artifacts CC-BY-4.0；
- iCANN 原始数据/权重不重分发，遵循 CC-BY-4.0；
- 详见 [LICENSE](../../LICENSE)、[THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md)。

## 7. 发布

- 本地 tag：`v0.2.0-p2`；
- 发布步骤：[docs/RELEASE.md](../RELEASE.md)。
