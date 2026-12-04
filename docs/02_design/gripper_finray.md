# Fin Ray 夹爪设计参考：Yao et al. (2024)

> 结论：**是，这就是我们要的 Fin Ray 方向**。这篇比“泛泛的柔性夹爪”更有价值，因为它给了
> 闭式静力学模型（CBCM）、几何接触约束、本体受力感知（无外置力传感器）以及优化后的
> 几何/材料参数。我们把它作为 P2/P3 的**夹爪主参考**。

## 1. 论文信息

- Jiaqiang Yao, Yuefa Fang, Xinhua Yang, Peiyi Wang, Luquan Li.
  *Design optimization of soft robotic fingers biologically inspired by the fin ray effect with intrinsic force sensing.*
  **Mechanism and Machine Theory** 191 (2024) 105472.
- 关键词：Fin Ray effect、compliant mechanism、CBCM、force sensing、NSGA-II、TPU95A。

## 2. 论文给我们的关键参数

<table align="center">
<thead>
<tr>
<th align="center">参数</th>
<th align="center">符号</th>
<th align="center">值</th>
<th align="center">备注</th>
</tr>
</thead>
<tbody>
<tr>
<td align="center">材料</td>
<td align="center">TPU95A</td>
<td align="center">E ≈ 26 MPa</td>
<td align="center">3D 打印 + 注塑混合工艺</td>
</tr>
<tr>
<td align="center">纵向梁分段长度</td>
<td align="center">L1a…L2c</td>
<td align="center">35 mm</td>
<td align="center">前/后梁各 3 段</td>
</tr>
<tr>
<td align="center">横梁长度</td>
<td align="center">Lc1 / Lc2</td>
<td align="center">25.5 / 12.8 mm</td>
<td align="center">两条横梁</td>
</tr>
<tr>
<td align="center">纵向梁厚度</td>
<td align="center">T1</td>
<td align="center">2 mm</td>
<td align="center">面内</td>
</tr>
<tr>
<td align="center">横梁厚度（初始）</td>
<td align="center">T2</td>
<td align="center">1 mm</td>
<td align="center">优化后 1.5 mm</td>
</tr>
<tr>
<td align="center">出平面厚度</td>
<td align="center">W</td>
<td align="center">20 mm</td>
<td align="center">指宽</td>
</tr>
<tr>
<td align="center">指尖顶角（初始）</td>
<td align="center">θ0</td>
<td align="center">21°</td>
<td align="center">优化后 17.8°</td>
</tr>
<tr>
<td align="center">横梁与 front beam 夹角</td>
<td align="center">—</td>
<td align="center">79.5°</td>
<td align="center">优化变量含 -10° 倾斜</td>
</tr>
<tr>
<td align="center">抓取对象（实验）</td>
<td align="center">—</td>
<td align="center">Ø20 mm 圆柱 / 25 mm 立方体</td>
<td align="center">论文先做刚性物体</td>
</tr>
</tbody>
</table>

论文的优化目标：适应度（接触点距离的标准差）与抓取力（最大驱动位移下的合力）；NSGA-II 得到 T2=1.5 mm、θ0=17.8°、横梁倾斜 -10°。

## 3. 论文方法：为什么适合我们

### 3.1 CBCM 闭式静力学

把每根柔性梁离散成若干 BCM 梁单元，串联求解大变形；相比 FEA：
- 论文报告轮廓误差 ≤1.28%、接触力误差 ≤2.44%（对 FEA）；
- 计算时间约 6.5–7.1 s vs FEA 17–18 s（论文老 CPU；对我们仍是“离线可用”）。

### 3.2 本体受力感知（intrinsic force sensing）

论文不装指尖力传感器，而是用**驱动位移 + 变形轮廓 + 几何接触约束 + 最小应变能**反算接触力：
- 优化前：平均绝对误差 0.060 N / 8.57%；优化后：0.083 N / 9.84%；
- 轮廓：0.774 mm / 5.29%（优化前）、1.335 mm / 10.06%（优化后）。

这对家用机器人非常重要：**少一个传感器、少一根线、少一个故障点**，而且我们仿真里天然能拿到“驱动位移/变形/接触力”的真值，可以做监督/校准。

### 3.3 实验设置

- 两指 FRE 夹爪，安装在双向丝杠的滑台上，步进电机驱动开合；
- 被抓物体固定在两只单轴力传感器上（0–10 N，0.01 N），3D 相机记录变形；
- 先做 Ø20 mm 圆柱、Ø30 mm 圆柱、25 mm 立方体；每组重复 3 次。

这套协议可以直接作为我们 P2 的**夹爪级验证**：先复现刚性圆柱/立方体的力-位移，再换豆腐。

## 4. 我们怎么把它放进 Tofu Grab-Sim

### 4.1 三层模型

<table align="center">
<thead>
<tr>
<th align="center">层</th>
<th align="center">模型</th>
<th align="center">用途</th>
<th align="center">速度</th>
</tr>
</thead>
<tbody>
<tr>
<td align="center"><strong>L1 解析</strong></td>
<td align="center">CBCM + 几何接触 + 最小应变能</td>
<td align="center">离线设计、力估计先验、标定初值</td>
<td align="center">秒级</td>
</tr>
<tr>
<td align="center"><strong>L2 MuJoCo</strong></td>
<td align="center">多段柔性指（铰链/等效梁）+ 软接触垫 + 豆腐 flex</td>
<td align="center">动态抓取、接触、滑移、闭环控制</td>
<td align="center">实时</td>
</tr>
<tr>
<td align="center"><strong>L3 学习</strong></td>
<td align="center">GNN/MLP 残差/代理</td>
<td align="center">加速 MPC、补偿 CBCM 与 MuJoCo 的偏差</td>
<td align="center">毫秒级</td>
</tr>
</tbody>
</table>

MuJoCo 里的 Fin Ray 指不必逐梁复刻 CBCM；用**等效多段铰链 + 扭转弹簧/阻尼**逼近 CBCM 的力-位移曲线，再用 CBCM/FEA 数据标定。这样既有 Fin Ray 的被动包络，又能和豆腐 flex 在同一时间步耦合。

### 4.2 关键差异：论文假设刚性物体，豆腐是软体

论文的几何接触约束假设被抓物体表面刚性、已知。豆腐会变形、接触面积会变大、应力分布会变。这是我们的**双柔顺（dual compliance）**问题，也是可以做出差异化的点：

1. **MuJoCo 全物理**：Fin Ray 柔性指 + 豆腐 flex + 接触，直接算耦合；作为 L2 真值。
2. **CBCM 观测器**：用 MuJoCo/真实变形更新“有效接触面”，再跑 CBCM 力估计；或
3. **残差学习**：`F_true - F_CBCM` 作为残差目标，输入豆腐类型/水含量、接触面积、驱动位移、变形；输出有界修正。

P2 先做刚性圆柱/立方体复现论文，确认夹爪模型；P2 后半段再上豆腐，把“双柔顺”作为单独实验。

### 4.3 代码接口（为真机留空间）

```text
src/tofu_sim/
├─ robots/
│  ├─ finray.py          # 几何/材料参数、CBCM 前向、MuJoCo 资产生成
│  ├─ gripper.py         # Gripper 协议：open/close/force/state
│  └─ panda.py           # Panda 适配器
├─ sensing/
│  ├─ force_observer.py  # CBCM / MuJoCo / real 三种实现
│  └─ tactile.py         # 预留：指尖触觉/阵列
├─ real2sim/
│  ├─ calibration.py     # 用真机数据拟合 E、T2、摩擦、零位
│  └─ dataset.py         # 真机/仿真统一 schema
configs/
├─ hardware/panda_finray.yaml   # 真机几何、电机、传感器、标定 ID
└─ gripper/finray.yaml          # 仿真夹爪参数
```

**真机数据 schema（预留）**：

<table align="center">
<thead>
<tr>
<th align="center">字段</th>
<th align="center">单位</th>
<th align="center">说明</th>
</tr>
</thead>
<tbody>
<tr>
<td align="center"><code>time</code></td>
<td align="center">s</td>
<td align="center">单调时间戳</td>
</tr>
<tr>
<td align="center"><code>source</code></td>
<td align="center">—</td>
<td align="center"><code>sim</code> / <code>real</code></td>
</tr>
<tr>
<td align="center"><code>tofu_type</code></td>
<td align="center">—</td>
<td align="center">silken/firm/extrafirm</td>
</tr>
<tr>
<td align="center"><code>water_content</code></td>
<td align="center">—</td>
<td align="center">若测；没有则填 <code>null</code></td>
</tr>
<tr>
<td align="center"><code>specimen_size</code></td>
<td align="center">m</td>
<td align="center">长宽高/直径</td>
</tr>
<tr>
<td align="center"><code>actuator_pos</code></td>
<td align="center">m</td>
<td align="center">电机/丝杠位移</td>
</tr>
<tr>
<td align="center"><code>actuator_current</code></td>
<td align="center">A</td>
<td align="center">可换算力</td>
</tr>
<tr>
<td align="center"><code>finger_markers</code></td>
<td align="center">m</td>
<td align="center">标记点 3D 坐标（相机）</td>
</tr>
<tr>
<td align="center"><code>contact_force</code></td>
<td align="center">N</td>
<td align="center">外置力传感器（真值）</td>
</tr>
<tr>
<td align="center"><code>contact_force_est</code></td>
<td align="center">N</td>
<td align="center">本体感知估计</td>
</tr>
<tr>
<td align="center"><code>object_pose</code></td>
<td align="center">m/rad</td>
<td align="center">物体位姿</td>
</tr>
<tr>
<td align="center"><code>calibration_id</code></td>
<td align="center">—</td>
<td align="center">标定文件哈希</td>
</tr>
</tbody>
</table>

只要真机数据按这个 schema 落盘，`real2sim/calibration.py` 就能直接读，不需要改仿真代码。

## 5. P2 验证顺序

1. **夹爪单体**：固定指根，刚性圆柱 Ø20 mm，驱动 0–20 mm，复现论文的力-位移（CBCM vs MuJoCo）。
2. **两指夹爪**：Ø20/Ø30 圆柱、25 mm 立方体，验证闭合/接触/力估计。
3. **豆腐圆柱**：φ8×10，和论文压缩数据对齐材料参数。
4. **豆腐方块**：30×30×20，双柔顺抓取；报告安全力窗口、滑移、破损。
5. **Panda 整机**：P3 接入。

## 6. 待确认

- 真机日后用**位置控制 + 电流估计力**，还是加**指尖触觉**？两者 schema 都留了。
- 丝杠/电机型号是否已知？没有的话，仿真先用“理想平行夹爪 + 力限”。
- 是否要复刻论文的 Ø20/Ø30 圆柱与 25 mm 立方体作为标准验证件？（建议要，成本低）

## 7. 引用

- Yao et al., *Mechanism and Machine Theory* 191 (2024) 105472.
- 论文实验/优化细节见 `docs/reference/finray_finger.txt`（本地提取文本，不入 git）。
