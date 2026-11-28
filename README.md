# 豆腐抓取 MuJoCo 仿真（Tofu-Sim）

面向家用机器人场景的 **豆腐抓取仿真与学习** 项目：以 Boes et al. (JMPS 2026) 的 iCANN 本构和 Zenodo 实验数据为材料基准，在 MuJoCo 中建立 silken / firm / extrafirm 三类豆腐、Panda 机械臂 + Fin Ray 柔性夹爪的抓取仿真，并用 GNN 代理 + MPC / 残差 RL 做闭环。

> 当前状态：**P0 数据 + P1 iCANN-FEM 30% 约束压缩与三豆腐渲染**。P2 抓取/P3 学习待做。

## 文档

- [技术路线 v0.3](<docs/00_workflow/tofu_grasp_workflow_v0.3.md>)
- [可编辑 draw.io 图](<docs/00_workflow/tofu_grasp_workflow_v0.3.drawio>)
- [Fin Ray 夹爪设计参考](<docs/02_design/gripper_finray.md>)
- [决策记录](<docs/01_requirements/decisions.md>)
- [数据卡（全量 123）](<docs/03_data/data_card.md>)
- [数据卡（paper108）](<docs/03_data/data_card_paper108.md>)
- [paper108 清单](<docs/03_data/paper108_manifest.md>)
- [应力符号核对](<docs/03_data/sign_convention.md>)
- [iCANN 权重清单](<docs/03_data/weights_inventory.md>)
- [iCANN 前向重实现（JAX 真值/NumPy 探索）](<docs/03_data/icann_reimplementation.md>)
- [iCANN-FEM × MuJoCo 30% 压缩](<docs/02_design/icann_fem.md>)
- [P1 渲染/接触验收要求](<docs/01_requirements/p1_render_acceptance.md>)
- [工程质量基线（日志/知识库/交付完整度）](<docs/01_requirements/engineering_baseline.md>)
- [P2 夹取验收要求](<docs/01_requirements/p2_acceptance.md>)
- [渲染架构：内置 viewer vs PBR/3DGS](<docs/02_design/rendering_architecture.md>)
- [调试知识库](<docs/07_debug/knowledge_base.md>)

## 目录

```text
configs/          数据、材料、仿真、控制配置
data/             原始与解压数据（gitignore）
docs/             中文文档：路线、需求、设计、数据卡、模型卡、复现
scripts/          CLI 入口（审计、提取参数、训练、评估）
src/tofu_sim/     可安装包
tests/            单元/集成/黄金回归
artifacts/        运行输出（gitignore）
tools/            图表渲染等辅助脚本
```

## 环境

- Python 3.12（`Tofu-Sim` conda 环境）
- MuJoCo 4.0.1
- 依赖：`numpy scipy pandas matplotlib pyyaml pydantic pyarrow pytest tqdm rich`；渲染：`pyvista` + `Pillow`

```bash
conda activate Tofu-Sim
python -m pip install -e ".[dev]"
```

## 快速开始（P0）

```bash
# 1) 解压 Zenodo 数据（只需一次）
python scripts/prepare_data.py --zip data/raw/iCANN_tofu.zip

# 2) 数据审计 + 数据卡
python scripts/audit_data.py --config configs/data/zenodo.yaml

# 3) 提取 iCANN 权重（不依赖 JAX）
python scripts/extract_weights.py --config configs/data/zenodo.yaml

# 4) 测试
pytest -q

# 5) P1 30% 压缩 + MuJoCo viewer
python scripts/contact30_path.py --tofu silken --strain 0.30 --inc 30 --iters 20 --viewer

# 6) 三种豆腐 + PyVista PBR/应力云图
for t in silken firm extrafirm; do
  python scripts/contact30_path.py --tofu $t --strain 0.30 --inc 30 --iters 20     --render-dir artifacts/render/p1_${t}_final
  python scripts/render_pbr_stress.py     --traj artifacts/render/p1_${t}_final/trajectory.npz     --out artifacts/render/pbr_${t} --tofu $t
done
```

## 约定

- 代码标识符用英文，物理公式、单位、假设用中文注释。
- 所有长度内部统一用 **m**，力用 **N**，应力用 **Pa**；数据卡里同时给原始单位（mm、µm、kPa）。
- 原始数据、权重、训练产物不进 git；只提交配置、脚本、文档和可复现摘要。
- 方块/夹持结果属于外推，报告必须与圆柱实验锚定结果分栏。

## 许可

待定（建议 MIT 或 Apache-2.0；涉及论文数据时遵循 Zenodo CC-BY-4.0）。
