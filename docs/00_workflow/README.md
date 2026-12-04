# 00_workflow · 技术路线图

本目录存放项目启动阶段的技术路线图，供讨论和修改，**不是最终交付文档**。

## 当前版本

**v0.2（2026-11-27）**：已吸收 Q1–Q5 的回答。

<table align="center">
<thead>
<tr>
<th align="center">文件</th>
<th align="center">说明</th>
</tr>
</thead>
<tbody>
<tr>
<td align="center"><code>tofu_grasp_workflow_v0.3.md</code></td>
<td align="center">主文档：Mermaid 总览、验证层级、夹爪选型、工程质量、P0 问题</td>
</tr>
<tr>
<td align="center"><code>tofu_grasp_workflow_v0.3.drawio</code></td>
<td align="center">draw.io 可编辑图</td>
</tr>
<tr>
<td align="center"><code>tofu_grasp_workflow_v0.3.svg</code></td>
<td align="center">矢量预览</td>
</tr>
<tr>
<td align="center"><code>tofu_grasp_workflow_v0.3.png</code></td>
<td align="center">位图预览</td>
</tr>
<tr>
<td align="center"><code>preview.html</code></td>
<td align="center">浏览器全屏预览（内嵌 SVG，当前为 v0.2）</td>
</tr>
</tbody>
</table>

## 历史版本

- `tofu_grasp_workflow_v0.1.*`：首版讨论稿（Panda + 2F-85、P0–P5、6 个门禁），保留作对比。

## 当前状态

- 夹爪：建议 Fin Ray 柔性二指为主（待确认），Robotiq Hand-E 对照，2F-85 只作刚性 baseline。
- 验证：V0 实验锚点 → V1 iCANN 前向 → V2 全物理 sim-to-sim → V3 未来真机。
- 方块：同材料参数外推，iCANN 前向 + 文献锚点 + 排序验证，报告单列。
- 待确认：P0-1 ~ P0-5（见 v0.2 文档第 8 节）。

## 修改流程

1. 小改文字/阶段：直接改 `tofu_grasp_workflow_v0.3.md` 的 Mermaid 和表格。
2. 大改布局：改 `tools/render_workflow.py` 顶部的 `LANES`、`INPUTS`、`VALIDATION`、`ENGINEERING`、`CONFIRMED`，运行：
   ```bash
   python tools/render_workflow.py
   python tools/render_workflow_png.py
   ```
3. 可视化微调：用 draw.io 打开 `.drawio`，改完导出 PNG/SVG 覆盖本目录文件。
4. 确认后：把决策写进 `docs/01_requirements/` 与 `docs/02_design/`，本图归档。

## 约定

- 阶段编号 `P0–P5` 与门禁 `G0–G5` 一旦确认，后续文档、代码目录、实验记录都沿用。
- 图中的“① 豆腐夹取 / ② 机械臂 / ③ 学习重跑”对应需求方的三步工作流。
- 所有阶段都必须有**可复现产出**（脚本/配置/数据卡/模型卡），不能只有截图。
- 方块/夹持结果属于外推，必须与圆柱实验锚定结果分栏报告。
