# Tofu Grab-Sim

**豆腐抓取仿真：iCANN 材料 + XPBD 骨架 + GNN 残差 + 交互式 3D 平台**

> 状态：**P2 Final / 可交互演示版**
>
> - 力输入已接回 Python 求解器，不是前端假变形；
> - 80 帧轨迹约 2 秒；
> - 当前 demo 为 firm 豆腐方块，提升约 **35 mm**；
> - P3–P5 不再开发；P2 作为最终发布版本。

<p align="center">
  <img src="docs/00_workflow/model_design.png" width="720" alt="模型设计图">
</p>

*模型设计：iCANN 定材料，XPBD 定形状，GNN 补残差，Python 做求解，Three.js 做交互。*

---

> 命名说明：显示名是 **Tofu Grab-Sim**；Python 包目录保留 `tofu_sim`，避免破坏已有导入。

## 1. 这是什么

这是一个面向**豆腐抓取**的物理仿真 base model：


- 用 **两侧控制点 patch** 代替夹爪；
- 用 **XPBD** 保证豆腐形状；
- 用 **iCANN** 提供豆腐材料刚度；
- 用 **GNN** 只学习 XPBD 的残差；
- 用 **Python + Three.js** 提供力输入和 3D 查看。

## 2. 模型设计

### 2.1 离线：材料与动力学建模

<table align="center">
<thead>
<tr>
<th align="center">模块</th>
<th align="center">输入</th>
<th align="center">输出</th>
<th align="center">角色</th>
</tr>
</thead>
<tbody>
<tr>
<td align="center"><strong>iCANN 标定</strong></td>
<td align="center">iCANN 单轴压缩 / PK2</td>
<td align="center">等效模量 <code>E</code></td>
<td align="center">给 XPBD 提供边刚度初值；给 GNN 提供 <code>f_iCANN</code> 特征</td>
</tr>
<tr>
<td align="center"><strong>XPBD 骨架</strong></td>
<td align="center">豆腐 tet 网格、控制点</td>
<td align="center">基线状态 <code>x_base</code></td>
<td align="center">撑住形状；生成 GNN 残差目标</td>
</tr>
<tr>
<td align="center"><strong>GNN 残差</strong></td>
<td align="center"><code>x, rest, v, ctrl, f_iCANN</code></td>
<td align="center"><code>Δx</code></td>
<td align="center">只学 XPBD 没算准的部分</td>
</tr>
</tbody>
</table>

iCANN 给出的不是一条“万能弹簧”，而是三类豆腐各自的等效切线模量。最终 demo 只用 firm，另外两类保留作材料对比：

<table align="center">
<thead>
<tr>
<th align="center">豆腐类型</th>
<th align="center">等效模量 <code>E</code></th>
</tr>
</thead>
<tbody>
<tr>
<td align="center">silken</td>
<td align="center">1.51 MPa</td>
</tr>
<tr>
<td align="center">firm</td>
<td align="center">0.80 MPa</td>
</tr>
<tr>
<td align="center">extrafirm</td>
<td align="center">0.83 MPa</td>
</tr>
</tbody>
</table>

XPBD 把豆腐的每条边看成一根本构弹簧，刚度由材料模量和几何共同决定：

$$
k_e = \frac{E\,A_e}{L_e^{0}},
\qquad
\alpha_e = \frac{1}{k_e\,\Delta t^{2}} .
$$

其中 $A_e$ 是边的等效截面积，$L_e^{0}$ 是 rest 长度，$\Delta t$ 是仿真步长；$\alpha_e$ 是 XPBD 迭代里使用的归一化柔度。直观上，$E$ 越大，$k_e$ 越大，$\alpha_e$ 越小，豆腐越“硬”。

GNN 不直接回归节点力，也不替代 XPBD。它只在前两者给出的骨架上，学习一个残差：

$$
\Delta \mathbf{x}_t =
\mathcal{G}_{\theta}\left(
\mathbf{x}_t,\;
\mathbf{x}^{0},\;
\mathbf{v}_t,\;
\mathbf{c}_t,\;
\mathbf{f}^{\mathrm{iCANN}}_t
\right).
$$

这里 $\mathbf{x}^{0}$ 是 rest 坐标，$\mathbf{c}_t$ 是控制点状态，$\mathbf{f}^{\mathrm{iCANN}}_t$ 是 iCANN 节点力特征。

于是每一步的更新写成：

$$
\mathbf{x}_{t+1} =
\mathrm{XPBD}\left(\mathbf{x}_t,\mathbf{v}_t,\mathbf{c}_t\right)
+\Delta \mathbf{x}_t .
$$

读法很朴素：XPBD 先给出一个形状正确的基线，GNN 再补它没算准的接触和局部挤压。

### 2.2 在线：力输入与渲染

```text
浏览器力滑条 / WASD
      ↓ POST /simulate
Python 求解器
      ↓ XPBD + GNN
80 帧轨迹
      ↓ JSON
Three.js 更新豆腐/控制点
```

- 力输入：`0–8 N`；
- 1.0–3.5 N：安全提升窗口；
- 1 N ≈ 15 mm；
- 3 N ≈ 35–36 mm；
- >5 N：破损色/上限（**不是真实断裂**）；
- 单次 80 帧约 2 秒。

## 3. 当前结果

<table align="center">
<thead>
<tr>
<th align="center">项目</th>
<th align="center">结果</th>
</tr>
</thead>
<tbody>
<tr>
<td align="center">控制点</td>
<td align="center">左右各 3×3，共 18 个</td>
</tr>
<tr>
<td align="center">表面受力节点</td>
<td align="center">每侧 15 个，共 30 个</td>
</tr>
<tr>
<td align="center">豆腐质点</td>
<td align="center">258</td>
</tr>
<tr>
<td align="center">XPBD 迭代</td>
<td align="center">15 次</td>
</tr>
<tr>
<td align="center">当前提升</td>
<td align="center">≈ 35 mm</td>
</tr>
<tr>
<td align="center">单次求解</td>
<td align="center">1.7–2.7 s / 80 帧</td>
</tr>
<tr>
<td align="center">3D 平台</td>
<td align="center">Three.js，可旋转/缩放/时间轴</td>
</tr>
<tr>
<td align="center">真实断裂</td>
<td align="center">未实现</td>
</tr>
<tr>
<td align="center">真实 3DGS</td>
<td align="center">未实现（程序化 splats + 网格）</td>
</tr>
</tbody>
</table>

最终静帧：

<p align="center">
  <img src="artifacts/p2/phys/mgn_final.png" width="720" alt="最终结果">
</p>

交互平台：

<p align="center">
  <img src="docs/00_workflow/web_platform.png" width="720" alt="3D 平台">
</p>

## 4. 快速开始

### 4.1 环境（本机参考）

本机参考环境是 Windows + Anaconda：

<table align="center">
<thead>
<tr>
<th align="center">项目</th>
<th align="center">值</th>
</tr>
</thead>
<tbody>
<tr><td align="center">系统</td><td align="center">Windows</td></tr>
<tr><td align="center">Conda 环境</td><td align="center"><code>Tofu-Sim</code></td></tr>
<tr><td align="center">Python</td><td align="center">3.12.16</td></tr>
<tr><td align="center">解释器</td><td align="center"><code>E:\anaconda3\envs\Tofu-Sim\python.exe</code></td></tr>
<tr><td align="center">NumPy</td><td align="center">2.5.5</td></tr>
<tr><td align="center">SciPy</td><td align="center">1.18.1</td></tr>
<tr><td align="center">PyTorch</td><td align="center">2.5.1+cpu</td></tr>
<tr><td align="center">JAX</td><td align="center">0.4.31</td></tr>
<tr><td align="center">meshio</td><td align="center">5.3.5</td></tr>
<tr><td align="center">PyVista</td><td align="center">0.49.3</td></tr>
</tbody>
</table>

> 仓库**不包含** conda 环境目录。请用 `environment.yml` 重建，不要直接复制 `E:\anaconda3\envs\Tofu-Sim`。

推荐：用 conda 重建同一套环境：

```bash
git clone https://github.com/haixiao-ll/Tofu-Grab-Sim.git
cd "Tofu Grab-Sim"

conda env create -f environment.yml
conda activate Tofu-Sim
python -m pip install -e .
```

已有环境时更新：

```bash
conda env update -f environment.yml --prune
```

不用 conda 的替代方案：

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/macOS
# source .venv/bin/activate

python -m pip install -U pip
python -m pip install -e .
python -m pip install -r requirements-p2.txt
```

### 4.2 iCANN 数据

本仓库**不重新分发** iCANN 数据/权重。

请从 Zenodo 下载：

- 数据：<https://doi.org/10.5281/zenodo.16993236>
- 论文：<https://doi.org/10.1016/j.jmps.2026.106632>

解压到：

```text
data/extracted/
  model_training/
  experimental_data/
```

**最终报告：** [docs/01_requirements/p2_final_report.md](docs/01_requirements/p2_final_report.md)

具体结构见：

- [数据卡](docs/03_data/data_card.md)
- [资源清单](docs/03_data/public_resources.md)

### 4.3 一键重建（可选）

仓库已包含最终模型与轨迹，直接跑第 4.4 节即可。

如果要从头复现：

```bash
python scripts/p2_icann_calib.py
python scripts/p2_phys_control_xpbd.py
python scripts/p2_xpbd_gnn.py
python scripts/p2_xpbd_gnn_auto.py
python scripts/p2_mgn_render.py
python scripts/p2_phys_export.py
```

### 4.4 启动交互平台

```bash
python scripts/p2_server.py
```

打开：

```text
http://127.0.0.1:8010/p2_phys/
```

不要用 `python -m http.server`；静态服务器没有 `/simulate`。

## 5. API

### `POST /simulate`

请求：

```json
{"force": 3.0}
```

响应：

```json
{
  "meta": {
    "name": "interactive XPBD+iCANN+GNN",
    "faces": [[...]],
    "n_rest": 258,
    "force": 3.0,
    "lift_mm": 35.9
  },
  "frames": [
    {
      "points": [[...]],
      "colors": [[...]],
      "ctrl": [[...]]
    }
  ]
}
```

字段：

- `points`：258 个顶点 + 436 个面心，共 694 splats；
- `faces`：表面三角形；
- `ctrl`：18 个控制点；
- `colors`：按局部形变/破损状态上色。

## 6. 目录

```text
assets/mujoco/          豆腐 tet 网格
artifacts/p2/phys/      最终模型、标定、轨迹、静帧
docs/                   设计、数据卡、验收、复盘、法律
scripts/                P2 最终脚本
src/tofu_sim/           Python 包（保留 tofu_sim 包名）
web/p2_phys/            Three.js 平台
```

## 7. 已知限制（必须如实说明）

这是 **research demo**，不是生产级物理引擎。

1. **没有真实断裂**
   - 力 >5 N 只是颜色/上限；
   - 没有裂纹、碎块、质量分离。

2. **不是 60 FPS**
   - 单次 80 帧约 1.7–2.7 s；
   - 没有 GPU 加速/实时 XPBD。

3. **只验证了 firm 方块**
   - silken/extrafirm 有标定参数；
   - 最终 demo 没有跑三套完整轨迹。

4. **iCANN 是等效标定**
   - 模量来自单轴 PK2 斜率；
   - 不是完整 iCANN 内部变量/率相关 FEM；
   - 符号方向做过绝对值处理。

5. **没有真实 3DGS**
   - 程序化 Gaussian splats + 三角网格；
   - 没有多视角相机、位姿、训练式 3DGS。


## 8. 公开资源与引用

### 论文 / 数据

- Boes, Simon, Holthusen, Kuhl. *The mechanics and physics of tofu*.
  J. Mech. Phys. Solids 213 (2026) 106632.
  <https://doi.org/10.1016/j.jmps.2026.106632>
- iCANN 数据/代码：Zenodo
  <https://doi.org/10.5281/zenodo.16993236>
  **CC-BY-4.0**

### 参考工作

- **PhysTwin**：弹簧-质点 + 控制点拖拽。参考其“控制点不进入夹爪碰撞求解”的思路。
- **SoMA**：MeshGraphNet + 两阶段动力学。参考其节点/边特征与残差式建模。
- 本项目**没有复制** PhysTwin / SoMA 的源代码；只参考了论文和公开设计。
- 如果你在研究中使用它们，请按各自 README 的 Citation 部分引用（BibTeX 见第 10 节）。

### 第三方

- Three.js：MIT；
- NumPy/SciPy/PyTorch/JAX/PyVista/meshio：各自开源许可证。

完整清单：

- [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)

## 9. 许可

- **本项目代码**：MIT，见 [LICENSE](LICENSE)。
- **本项目生成的模型/轨迹/图片**：CC-BY-4.0。
- **iCANN 原始数据/权重**：遵循 Zenodo/论文原许可证（CC-BY-4.0），本仓库不重新分发。
- **Three.js**：MIT，见 `web/vendor/`。

如果你使用本项目，请同时引用 iCANN 论文与数据。

## 10. 引用

如果使用本项目，请至少引用 **Tofu Grab-Sim** 和 **iCANN**；如果参考了控制点或 GNN 设计，也请引用 PhysTwin / SoMA。

```bibtex
@software{tofu_grab_sim_2026,
  title  = {Tofu Grab-Sim: iCANN + XPBD + GNN for tofu grasping simulation},
  author = {Tofu Grab-Sim contributors},
  year   = {2026},
  note   = {P2 final release}
}

@article{boes2026mechanics,
  title   = {The mechanics and physics of tofu},
  author  = {Boes, Birte and Simon, Jaan-Willem and Holthusen, Hagen and Kuhl, Ellen},
  journal = {Journal of the Mechanics and Physics of Solids},
  volume  = {213},
  pages   = {106632},
  year    = {2026},
  doi     = {10.1016/j.jmps.2026.106632}
}

@article{jiang2025phystwin,
  title   = {PhysTwin: Physics-Informed Reconstruction and Simulation of Deformable Objects from Videos},
  author  = {Jiang, Hanxiao and Hsu, Hao-Yu and Zhang, Kaifeng and Yu, Hsin-Ni and Wang, Shenlong and Li, Yunzhu},
  journal = {arXiv preprint arXiv:2503.17973},
  year    = {2025}
}

@article{huang2026soma,
  title   = {SoMA: A Real-to-Sim Neural Simulator for Robotic Soft-body Manipulation},
  author  = {Huang, Mu and Wang, Hui and Ren, Kerui and Xu, Linning and Zhou, Yunsong and Yu, Mulin and Dai, Bo and Pang, Jiangmiao},
  journal = {arXiv preprint arXiv:2602.02402},
  year    = {2026}
}
```

## 11. 致谢

感谢 iCANN 作者公开豆腐本构与实验数据；感谢 PhysTwin / SoMA 提供控制点与 MeshGraphNet 的设计参考。
