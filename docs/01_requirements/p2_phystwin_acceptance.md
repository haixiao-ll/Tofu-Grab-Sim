# P2 PhysTwin-lite 豆腐控制点仿真

## 结论

不再使用 Fin Ray 指骨和夹爪碰撞，改为 PhysTwin 的**控制点拖拽**：

- 豆腐：258 质点，tet 网格派生弹簧；
- 两侧控制点：各 3×3，贴在豆腐侧面；
- 控制点与最近豆腐点用 XPBD 距离约束连接；
- 控制点先向内收 1 mm，再提升 35 mm；
- 输出 80 帧轨迹。

## 结果

- 最终 zmin = 0.03495 m；
- 最终 zmax = 0.05501 m；
- 提升量 ≈ 35 mm；
- 局部形变 `max |x - (rest + lift)|` ≈ 0.21 mm；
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
