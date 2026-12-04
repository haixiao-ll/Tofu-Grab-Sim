# 渲染架构：MuJoCo 内置 vs PBR / 3DGS

> 结论先说：**经典 `mujoco.viewer` 不能完整渲染 PBR，也不能直接渲染 3DGS。**
> MuJoCo 负责物理/接触/刚体；PBR 和 3DGS 必须走独立渲染层，或自定义一个集成窗口。

## 1. 三个渲染层

### A. `mujoco.viewer`（内置 3D）

- 用途：物理调试、接触检查、快速看形变；
- 材质：`rgba`、`specular`、`shininess`、纹理；
- 光照：MuJoCo 自带 headlight + 场景 light；
- 不支持：SSAO、完整 PBR 贴图、软阴影、3DGS。

**能做**：暖白豆腐、金属压头、半透明腔体、隐藏碰撞腔壁。
**不能做**：PyVista 图里的 PBR/SSAO 效果、3DGS 神经渲染。

### B. MuJoCo Studio

- 是独立应用/渲染器，不等同于 `mujoco.viewer`；
- 可能有更高质量的光照/材质，但**没有 3DGS primitives**；
- 需要单独验证 API/导出，不作为当前 P1 依赖。

### C. PyVista / Blender / 3DGS 自定义渲染层

- 读 FEM 表面顶点 + 应力；
- PBR/SSAO/材质节点由渲染器负责；
- 可与 MuJoCo 共用一个窗口/时间步，但**不是内置 viewer**；
- 3DGS 只能作为外观层（多视角训练），**不能直接作为 MuJoCo geom/material**。

## 2. 当前 P1 的真实分工

<table align="center">
<thead>
<tr>
<th align="center">模块</th>
<th align="center">负责</th>
</tr>
</thead>
<tbody>
<tr>
<td align="center">iCANN-FEM</td>
<td align="center">本构、PK2、节点力、内部变量</td>
</tr>
<tr>
<td align="center">MuJoCo</td>
<td align="center">碰撞/接触（压头、腔体）、刚体位姿、viewer</td>
</tr>
<tr>
<td align="center">PyVista</td>
<td align="center">离屏 PBR + 逐顶点 S33</td>
</tr>
</tbody>
</table>

`flex 'tofu' is not rigid and has no equality constraints or passive forces` 是**预期警告**：

- 我们故意不使用 MuJoCo flex 的 `<elasticity>`；
- flex 只是运动学碰撞代理/视觉网格；
- 如果直接 `mj_step` 让 flex 自由积分，它没有内聚力，会不合理；
- 当前 P1 路径用 `mj_forward` 算接触、按 FEM 位置更新 qpos，所以警告不影响结果。

## 3. 能不能把 PBR 直接放进内置 3D？

**完整 PBR：不能。** 只能：

1. 用 MuJoCo 材质/纹理做近似（当前暖白/米黄）；
2. 自定义 PyVista/Blender 窗口，把 MuJoCo 物理和 PBR 合在一个界面；
3. 研究 MuJoCo Studio 的高质量渲染，但不承诺 3DGS。

## 4. 3DGS 的定位

3DGS 是**外观重建/神经渲染**，不是物理几何：

- 不能给 MuJoCo 提供应力/接触；
- 不能直接作为 `geom` 或 `material` 塞进 `mujoco.viewer`；
- 可行路线：FEM 提供几何 + 3DGS 提供外观，由自定义渲染器合成；
- 需要多视角训练、相机标定、动态形变适配，成本高。

## 5. 建议

- P1：接受 PyVista PBR + S33（已验收）；内置 viewer 只做调试。
- P2：做**自定义集成 viewer**（PyVista/Qt + MuJoCo 物理）：
  - 一个窗口同时显示机械臂/夹爪（MuJoCo）+ 豆腐 PBR/接触边缘应力；
  - 3DGS 作为可选外观层，不阻塞物理；
- 若必须“MuJoCo 内置 3D 且 PBR/3DGS”，需要改 MuJoCo 渲染器/写 plugin，工作量远大于 P1/P2。
