# 发布说明：P2 Final

版本：`v0.2.0-p2`
状态：**release candidate，等待 PyCharm 2025 Push**

---

## 1. 发布范围

包含：

- P2 最终代码；
- 最终 GNN 模型 `xpbd_gnn.pt`；
- 标定 `icann_calib.json`；
- 轨迹 `xpbd_gnn_auto.npz`；
- 静帧 `mgn_final.png`；
- 3D 平台 `web/p2_phys/`；
- 详细 README、模型设计图、前期流程图；
- 法律文件：`LICENSE`、`THIRD_PARTY_NOTICES.md`。

不包含：

- iCANN 原始数据/权重；
- 旧 FinRay / SOFA / 纯 GNN 代码；
- P3–P5；
- 机械臂/夹爪；
- 真实断裂/真实 3DGS。

## 2. 发布前检查

```bash
git status
git log --oneline -5
python -m pytest -q
python -m compileall -q scripts src
```

### 快速功能检查

```bash
python scripts/p2_server.py
```

另开终端：

```bash
curl -X POST http://127.0.0.1:8010/simulate \
  -H "Content-Type: application/json" \
  -d "{\"force\": 3.0}"
```

预期：

- HTTP 200；
- `frames` 长度 80；
- `meta.lift_mm` 约 35；
- 耗时约 2 秒。

浏览器：

```text
http://127.0.0.1:8010/p2_phys/
```

## 3. 用 PyCharm 2025 Push

1. 打开 PyCharm 2025，打开项目根目录：
   ```text
   项目根目录（包含 pyproject.toml）
   ```
2. `Git` 工具窗 → `Commit`：
   - 勾选本次 README、docs、legal、release 文件；
   - Commit message：
     ```text
     release: P2 final v0.2.0-p2
     ```
3. `Git` → `Manage Remotes`：
   - 添加 GitHub 仓库 URL，例如：
     ```text
     https://github.com/<user>/<repo>.git
     ```
   - remote 名称用 `origin`。
4. `Git` → `Push`：
   - 选择 `origin`；
   - 分支 `master`；
   - 如果远程仓库为空，PyCharm 会提示设置 upstream，确认即可。
5. 打 tag：
   ```bash
   git tag -a v0.2.0-p2 -m "P2 final: iCANN + XPBD + GNN"
   git push origin v0.2.0-p2
   ```
6. GitHub 网页：
   - `Releases` → `Draft a new release`；
   - choose tag `v0.2.0-p2`；
   - title：`Tofu Grab-Sim Final`；
   - 上传 `dist/tofu-grab-sim-p2-v0.2.0.zip`；
   - 发布。

> 如果 PyCharm 提示“non-fast-forward”，先在 PyCharm 里 `Pull`，再 Push；不要强推。

## 4. Release Notes 草稿

```markdown
# Tofu Grab-Sim Final

iCANN material + XPBD skeleton + GNN residual + interactive 3D platform.

## Highlights
- 18 control points, 15 surface nodes per side
- ~35 mm lift at 3 N
- POST /simulate: force input → Python solver → 80-frame trajectory in ~2 s
- Three.js platform with force slider / WASD / timeline
- Detailed model design and early-stage workflow figures

## Known limitations
- No real fracture; >5 N is a color/cap only
- Not 60 FPS
- Only firm block fully demonstrated
- iCANN is an equivalent tangent calibration, not full FEM
- No true 3DGS, no robot arm/gripper
- No P3-P5

## Resources
- iCANN paper: https://doi.org/10.1016/j.jmps.2026.106632
- iCANN data: https://doi.org/10.5281/zenodo.16993236 (CC-BY-4.0)

## License
Code MIT; generated artifacts CC-BY-4.0; upstream data/weights not redistributed.
```

## 5. 本地归档

生成发布包：

```bash
git archive --format=zip --output=dist/tofu-grab-sim-p2-v0.2.0.zip HEAD
```

如果 `dist/` 不存在：

```bash
mkdir -p dist
```

包内不包含：

- `data/`；
- `.git/`；
- `.dsh-vision-router/`；
- `__pycache__`。

## 6. 发布后

- 检查 README 图片是否能正常显示；
- 检查 `docs/00_workflow/model_design.png`；
- 检查 Release 附件；
- 把 tag 与 release URL 记录下来；
- 不再开 P3–P5。

## 7. 法律检查

- `LICENSE`：MIT，仅覆盖本项目代码；
- `THIRD_PARTY_NOTICES.md`：iCANN / Three.js / 依赖；
- `docs/03_data/public_resources.md`：数据下载与不重分发声明；
- 不要把 `data/`、iCANN 原始权重、论文 PDF 提交到公开仓库。
