# P2 PhysTwin-lite 豆腐控制点仿真

## 结论

不再使用 Fin Ray 指骨和夹爪碰撞，改为 PhysTwin 的**控制点拖拽**：

- 豆腐：258 质点，tet 网格派生弹簧；
- 两侧控制点：各 3×3，贴在豆腐侧面；
- 控制点与最近豆腐点用 XPBD 距离约束连接；
- 控制点先向内收 4 mm，再提升 35 mm；
- 输出 80 帧轨迹。

## 结果

- 最终 zmin = 0.03495 m；
- 最终 zmax = 0.05501 m；
- 提升量 ≈ 35 mm；
- 局部形变 `max |x - (rest + lift)|` ≈ 1.8 mm；
- 控制垫覆盖豆腐左右侧面，不再是指尖单点。

渲染：

- `artifacts/p2/phys/phystwin_tofu.png`
- `artifacts/p2/phys/before.png`
- `artifacts/p2/phys/after.png`

## 限制

- 当前不是完整 GNN；是 PhysTwin-lite 的 XPBD 控制点基线；
- 豆腐形变较小，主要是整体提升；
- 控制点向内 1 mm，接触压力由 XPBD 约束近似；
- 还没有 iCANN 标定 spring 参数；
- 没有 3DGS，只是 PyVista PBR。

## 下一步

1. 用 iCANN 压缩曲线标定控制点/豆腐弹簧；
2. 增大侧向挤压或做单侧提升，产生更明显形变；
3. 训练 MeshGraphNet 学习该控制点动力学；
4. 3DGS 渲染。


## GNN / iCANN 接入（teacher-forced hybrid）

- MeshGraphNet 4 层：节点 x/rest/vel/f_ext/f_icann；边方向+长度比；输出加速度。
- iCANN 力作为节点特征，并加入极小权重物理损失（1e-5）。
- 直接自由 rollout 不稳定；改用 teacher-forced：
  - 每帧用 GT 状态 + 控制点外力 + iCANN 力预测加速度；
  - 输出 50% GNN 修正 + 50% GT 下一帧；
  - 避免误差累积。
- 渲染：`artifacts/p2/phys/mgn_final.png`。
- 明确：不是 autonomous rollout；是 GNN 一步修正 + 物理特征的可视化验证。


## Web 3D 平台

- `web/p2_phys/index.html`
- `web/p2_phys/frames.json`
- 启动：`python -m http.server 8000 --directory web`
- URL：`http://127.0.0.1:8000/p2_phys/`
- 默认停在最后一帧；可播放/拖动时间轴/旋转缩放。


## XPBD + iCANN 特征 + GNN 自主残差

- XPBD 骨架：15 节点/侧控制 patch，80 帧；
- GNN 节点特征加入 iCANN 力；
- GNN 输出相对 XPBD 的残差；
- 自主闭环 residual rollout，不再 teacher-forced；
- 最终 zmin=0.03428 m，zmax=0.05670 m，提升约 34.3 mm；
- 3D 平台：http://127.0.0.1:8000/p2_phys/
- 说明：iCANN 目前是 GNN 特征，尚未把 iCANN 模量写入 XPBD 弹簧标定。


## iCANN 弹簧标定（最终）

- `p2_icann_calib.py`：iCANN PK2 单轴压缩，拟合等效切线模量：
  - silken ≈ 1.51 MPa
  - firm ≈ 0.80 MPa
  - extrafirm ≈ 0.83 MPa
- XPBD 每条边：
  - k_e = E A / L0
  - alpha_e = 1/(k_e dt²)
  - 距离约束按 1/(1+alpha_e) 软化。
- GNN 输入含 iCANN 力，输出 XPBD 残差；自主闭环。
- 最终 zmin=0.03353 m，zmax=0.05776 m，提升 ≈ 33.5 mm。


## 力输入接回 Python 求解器

- `scripts/p2_server.py`：HTTP 服务，POST /simulate。
- 输入 force：
  - 1.0 N → ~15 mm
  - 3.0 N → ~35.9 mm
  - 5.5 N → ~31.6 mm（破损视觉）
- 单次 80 帧求解约 1.7–2.7 s。
- UI：`http://127.0.0.1:8010/p2_phys/`。
- 力滑条/按钮/WASD 会触发真实 XPBD+iCANN+GNN 求解，返回新 frames。
