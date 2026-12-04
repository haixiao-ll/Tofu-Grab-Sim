# Fin Ray / Hand-E 仿真参考与建模笔记

> 目的：记录联网调研结果，避免再把 Fin Ray 当成两块刚性板。

## 1. 论文参数（Yao et al., MMT 2024）

<table align="center">
<thead>
<tr>
<th align="center">参数</th>
<th align="center">值</th>
</tr>
</thead>
<tbody>
<tr>
<td align="center">材料</td>
<td align="center">TPU95A, E≈26 MPa</td>
</tr>
<tr>
<td align="center">纵向梁分段</td>
<td align="center">35 mm</td>
</tr>
<tr>
<td align="center">横梁长度</td>
<td align="center">25.5 / 12.8 mm</td>
</tr>
<tr>
<td align="center">纵向梁厚 T1</td>
<td align="center">2 mm</td>
</tr>
<tr>
<td align="center">横梁厚 T2</td>
<td align="center">1.5 mm</td>
</tr>
<tr>
<td align="center">出平面厚度 W</td>
<td align="center">20 mm</td>
</tr>
<tr>
<td align="center">指尖顶角</td>
<td align="center">17.8°</td>
</tr>
<tr>
<td align="center">横梁角</td>
<td align="center">79.5°</td>
</tr>
<tr>
<td align="center">实验对象</td>
<td align="center">Ø20/Ø30 圆柱、25 mm 立方体</td>
</tr>
</tbody>
</table>

论文方法：CBCM 闭式静力学 + 几何接触约束 + 最小应变能，反算接触力；
不是刚性板模型。

## 2. 现有项目

- [FinRayGripper_GazeboClassic](https://github.com/Ronaldo-Urquiza/FinRayGripper_GazeboClassic)
  - ROS2/Gazebo Classic；刚性连杆 + 关节的 Fin Ray 近似。
  - 可参考：指骨分段、关节轴、碰撞体组织。
- [finray-gripper-fea](https://github.com/9697psh/finray-gripper-fea)
  - Ansys MAPDL/PyMAPDL；Fin Ray 指 FEA、抓取重量上限。
  - 可参考：TPU 超弹性、梁厚/角度对刚度影响。
- [Touch-Sensing-Fin-Ray-Gripper](https://github.com/StefanRohringer/Touch-Sensing-Fin-Ray-Gripper)
  - 3D 打印 Fin Ray + 磁/三轴触觉；硬件结构参考。
- [vekkax/Fin-ray-Soft-Gripper](https://github.com/vekkax/Fin-ray-Soft-Gripper)
  - 多机器人 Fin Ray 夹爪；结构/控制参考。
- [Robotiq Hand-E 产品页](https://blog.robotiq.com/hubfs/Hand-E_Adaptive_Gripper_ProductSheet_EN_2024-11_WEB.pdf)
  - 行程约 50 mm，力 20–185 N；对照时不应把它做成刚性平板。

## 3. 正确建模路线

### 3.1 手指

不要只画两块板。至少：

```text
front beam: 3 段
back beam: 3 段
cross beams: 2–3 根
soft pad: 1 层
```

每段梁用 **PRB/CBCM 或 XPBD 梁**，节点有弯曲刚度；
接触力会让梁弯曲，指垫包络豆腐。

### 3.2 豆腐

iCANN-GNN 作为内力/材料约束；接触用 **XPBD 法向 + 摩擦锥**：

```text
C_n = n·(x - pad)
C_t = tangential relative displacement
Δλ = (-C - αλ)/(w+α)/dt²
λ_t ≤ μ λ_n
```

不再使用 `x += lift` 的整块位置约束。

### 3.3 双向耦合

手指和豆腐在同一 XPBD 子步中求解：

1. 预测豆腐和指骨位置；
2. 检测指垫-豆腐接触；
3. 同时求解法向/切向约束；
4. 更新豆腐和指骨；
5. 从 λ 读接触力、滑移、破损指标。

## 4. 3DGS 数据问题

- iCANN 论文/数据主要是豆腐压缩/本构，不含多视角 RGB、相机位姿、夹爪视频；
- 因此不能从论文数据直接训练真正 3DGS；
- 当前 Web 的 Gaussian 点是**程序化 splats**，不是训练式 3DGS；
- 要真 3DGS，需要另采多视角数据或使用 PhysTwin/SoMA 的数据管线。

## 5. 当前实现的明确缺陷

- 指骨仍是刚性梁框架，没有梁弯曲；
- 接触/提升仍是位置投影；
- 3DGS 是程序化点，不是训练式；
- 圆柱只有 firm；
- Hand-E 只是几何对照。

下一步先做 XPBD 指骨+豆腐双向接触，再谈 3DGS。


## 6. Fin Ray 到底怎么夹

不是“两块板绕根部合拢”。

1. 基座在上、指尖朝下；
2. 驱动让两指基座向内平移；
3. **front（靠近豆腐）梁先接触**；
4. 接触力通过斜横梁传到 **back（外侧）梁**；
5. back 梁屈曲，front 梁被带着向豆腐包络；
6. 接触点从指尖向指腹迁移，形成面接触；
7. 豆腐也变形，形成双柔顺。

所以指骨必须：
- front/back 两根纵向梁；
- 2–3 根斜横梁（约 79.5°）；
- 根部宽约 25.5 mm、尖部约 12.8 mm；
- 指尖角约 17.8°；
- 基座在上、指尖朝下；
- 梁可弯曲，不是刚体。

我们之前 Web 的问题：
- 基座/指尖上下颠倒；
- 左右指镜像写反；
- 横梁近似水平，没有 79.5° 斜角；
- 指骨刚体，不会包络。

已修上下和左右；梁弯曲和斜横梁仍待做。


## 7. 当前已落地的 2D 梁模型

- `scripts/p2_finray_beam.py`：8 节点（front/back 各 4）、6 段纵梁、3 根横梁 + tip/root cap；
- 距离/弯曲约束 + 豆腐侧平面接触；
- 输出 `web/p2_3dgs/fingers.json`；
- Web 查看器已改为读取这些节点并实时重建梁框架；
- 仍不是完整 CBCM：没有求解梁端力/弯矩，也没有和豆腐 XPBD 双向耦合；接触仍是几何投影。
