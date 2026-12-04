# 公开资源清单

本仓库不重新分发 iCANN 原始数据/权重；以下资源需自行下载。

## 1. 必选

| 资源 | 用途 | 链接 | 许可 |
|:---:|:---:|:---:|:---:|
| iCANN tofu 数据 | 材料标定、训练数据 | <https://doi.org/10.5281/zenodo.16993236> | CC-BY-4.0 |
| iCANN 论文 | 本构/数据说明 | <https://doi.org/10.1016/j.jmps.2026.106632> | 论文版权归作者/出版社 |

下载后解压到：

```text
data/
  raw/
    iCANN_tofu.zip          # 可保留，gitignore
  extracted/
    model_training/         # 论文参考代码 + 权重
    experimental_data/      # 实验曲线
```

只需要 **firm** 跑最终 demo；`silken` / `extrafirm` 用于材料对比。

## 2. 代码依赖

```bash
python -m pip install -e .
python -m pip install -r requirements-p2.txt
```

关键依赖：

- Python 3.12
- NumPy / SciPy
- PyTorch（GNN）
- JAX 0.4.31（iCANN 参考前向）
- meshio（tet 网格）
- PyVista（离屏渲染）

## 3. 设计参考

| 工作 | 参考点 | 是否复制代码 |
|:---:|:---:|:---:|
| PhysTwin | 弹簧-质点 + 控制点 | 否 |
| SoMA | MeshGraphNet 两阶段动力学 | 否 |
| iCANN | 豆腐本构 / 实验数据 | 使用其数据，不复制训练代码到运行时 |

## 4. 资源许可摘要

- **本项目代码**：MIT。
- **本项目生成模型/轨迹/图片**：CC-BY-4.0。
- **iCANN 原始数据/权重**：CC-BY-4.0，需保留作者归属。
- **Three.js**：MIT。

完整第三方声明见：

- [THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md)

## 5. 不要提交到公开仓库

`.gitignore` 已忽略：

```text
data/
artifacts/
*.npz
*.pkl
*.zip
.tmp/
```

本仓库为了可复现，**强制跟踪**了少量最终产物：

```text
artifacts/p2/phys/control_xpbd.npz
artifacts/p2/phys/icann_calib.json
artifacts/p2/phys/xpbd_gnn.pt
artifacts/p2/phys/xpbd_gnn_auto.npz
artifacts/p2/phys/mgn_final.png
artifacts/p2/phys/run.jsonl
web/p2_phys/frames.json
```

不要把 `data/` 或原始 iCANN 权重加进 git。
