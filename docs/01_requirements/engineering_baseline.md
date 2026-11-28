# 工程质量基线（日志 / 知识库 / 交付完整度）

> 适用于 P0–P5；任何阶段不允许“只给截图/口头结果”。

## 1. 日志

每次运行必须写 JSONL：

```text
artifacts/logs/<case>/<name>_<timestamp>/events.jsonl
```

至少字段：

- `config`：参数、模型、网格；
- `residual`：`inc/it/tag/rmax/ncon/cfmax/finite`；
- `state`：`C`、`S33`、`finite`；
- `nan`：坏顶点/单元；
- `penetration`：穿透量；
- `render_state`：proxy 高度、mocap 位置。

检查：

```bash
python scripts/inspect_run_log.py --latest
```

## 2. 知识库

`docs/07_debug/knowledge_base.md`：

- 现象 → 日志证据 → 根因 → 修复 → 复现命令；
- 每次发现 NaN/不收敛/穿透，先看日志，再入知识库；
- 旧命令保留为历史，但当前入口必须标明。

## 3. 交付完整度

每个阶段结束必须同时有：

1. 可运行脚本（用户自己可复现）；
2. 配置/参数；
3. JSONL 日志；
4. 渲染/图（PNG/GIF/视频）；
5. 验收单（指标、边界、非目标）；
6. README/ADR/复现命令。

缺一项即不算阶段完成。

## 4. P1 当前证据

- 脚本：`scripts/contact30_path.py`、`scripts/render_pbr_stress.py`
- 日志：`artifacts/logs/contact_path/.../events.jsonl`
- 渲染：`artifacts/render/pbr_{silken,firm,extrafirm}/`、`pbr_three_tofu.png`
- 验收单：`docs/01_requirements/p1_render_acceptance.md`
- 流程：`docs/00_workflow/tofu_grasp_workflow_v0.3.md`

## 5. P2 追加要求

- P2 必须补 Blender/3DGS 外观层（若 P1 仅 PyVista PBR）；
- 应力云图必须做接触/边缘应力场，不再只给均匀场；
- 抓取视频必须带夹持力/滑移/失败标记；
- 日志必须记录接触点、夹持力、滑移、失败原因。
