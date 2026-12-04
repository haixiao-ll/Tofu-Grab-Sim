# -*- coding: utf-8 -*-
"""生成"豆腐抓取 MuJoCo 仿真"技术路线图。

输出:
  docs/00_workflow/tofu_grasp_workflow_v0.1.svg
  docs/00_workflow/tofu_grasp_workflow_v0.1.drawio
  docs/00_workflow/preview.html

只依赖 Python 标准库。改图时优先修改本文件顶部的 LANES / INPUTS / FOOTER，
再运行:  python tools/render_workflow.py
"""

from __future__ import annotations

from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "00_workflow"
OUT.mkdir(parents=True, exist_ok=True)

W, H = 1840, 1520
FONT = "Microsoft YaHei, Segoe UI, PingFang SC, sans-serif"
INK = "#0F172A"
MUTED = "#475569"
FAINT = "#94A3B8"
BORDER = "#E2E8F0"

LANE_X, LANE_W = 40, 1660
LANE_LABEL_W = 170
CARD_X0, CARD_W, CARD_H, CARD_STEP = 226, 262, 92, 286
LANE_Y0, LANE_H, LANE_GAP = 270, 150, 18

# ---------------------------------------------------------------------------
# 内容：每个阶段 5 张卡片；lines 已手工断行，保证 SVG 中不溢出。
# ---------------------------------------------------------------------------
LANES = [
    {
        "code": "P0",
        "name": "基线与数据",
        "color": "#64748B",
        "gate": "G0 · 数据与参数可复现",
        "out": ["data_card.md", "params.json"],
        "cards": [
            ("数据审计", ["108 条压缩曲线：3 类豆腐", "5 种速率；单位/缺失/异常核对"]),
            ("曲线解析", ["λ = g / g0，P = F / (A0·λ)", "高斯平滑 + 时间重采样"]),
            ("统一数据层", ["Parquet + 数据字典", "按试样划分 train / val / test"]),
            ("参数复核", ["iCANN 权重 → ψ_eq/ψ_neq/φ", "三类豆腐参数表 + 单位检查"]),
            ("协议与指标", ["R²/RMSE、峰值力、滑移、破损", "建立可复现实验协议"]),
        ],
    },
    {
        "code": "P1",
        "name": "本构 → MuJoCo",
        "color": "#0F766E",
        "gate": "G1 · 30% 接触压缩 + 无穿透 + 三豆腐渲染",
        "out": ["contact30_path.py", "p1_final/"],
        "cards": [
            ("iCANN 本构核", ["ψ_eq/ψ_neq/φ → PK2", "JAX 原版逐步 diff = 0"]),
            ("iCANN-FEM", ["逐 tet PK2 → 节点力 → qfrc", "MuJoCo flex 仅作碰撞代理"]),
            ("30% 压缩", ["C11=C22=1.000000，C33=0.4900", "顶部穿透 ≈5.7e-12 m"]),
            ("三豆腐", ["silken/firm/extrafirm", "三种颜色；30 帧 finite"]),
            ("PBR + 应力云图", ["豆腐 PBR + S33 云图", "before/after + GIF"]),
        ],
    },
    {
        "code": "P2",
        "name": "豆腐夹取 ①",
        "color": "#1D4ED8",
        "gate": "G2 · 安全力窗口 + 夹爪对比 + P2 渲染",
        "out": ["grasp_dataset", "P2 render"],
        "cards": [
            ("夹爪建模", ["Fin Ray 柔性指 + 硅胶垫 + 触觉", "Hand-E 对照；力闭环"]),
            ("抓取场景", ["圆柱/方块、桌面、重力", "初始位姿 ± 扰动"]),
            ("加载协议", ["位移 / 力斜坡 / 恒力", "夹持→提升→保持→释放"]),
            ("参数扫描", ["夹持力×速度×位置×摩擦", "每类 ≥ 3k episodes"]),
            ("失效与渲染", ["滑移/跌落/塑性 + 安全力窗口", "接触/边缘应力 + Blender/3DGS"]),
        ],
    },
    {
        "code": "P3",
        "name": "机械臂力控 ②",
        "color": "#4338CA",
        "gate": "G3 · 成功率≥90% / 力限",
        "out": ["controller", "baseline 报告"],
        "cards": [
            ("机器人", ["Panda + Fin Ray 柔性夹爪", "Hand-E / 2F-85 对照"]),
            ("技能序列", ["接近→对中→闭合", "提升→搬运→放置"]),
            ("力控", ["笛卡尔阻抗 + 夹持力闭环", "重力补偿 + 力限幅"]),
            ("滑移感知", ["本体/视觉估计 slip ratio", "滑移触发增力/停止"]),
            ("基线对比", ["恒力/力斜坡/阻抗/MPC", "统一指标复跑"]),
        ],
    },
    {
        "code": "P4",
        "name": "代理与策略 ③",
        "color": "#7C3AED",
        "gate": "G4 · 误差≤5% / ≥100Hz",
        "out": ["model_card", "surrogate.onnx"],
        "cards": [
            ("数据集", ["P2/P3 轨迹 + 实验曲线", "安全力标签 + 失败样本"]),
            ("神经代理", ["GNN/MLP：变形、接触力、滑移", "SoMA 式力驱动 rollout"]),
            ("策略学习", ["残差 RL / 抓取力规划", "课程学习 + 域随机化"]),
            ("训练与蒸馏", ["PyTorch（RTX 3080 Ti）", "ONNX 导出 + 批推理"]),
            ("速度-精度", ["推理 ≥ 100 Hz", "相对全物理加速 ≥ 100×"]),
        ],
    },
    {
        "code": "P5",
        "name": "闭环与发布",
        "color": "#BE123C",
        "gate": "G5 · v1.0 可复现达标",
        "out": ["v1.0 · 报告 · demo", "复现手册"],
        "cards": [
            ("闭环控制", ["代理 MPC/策略 → 全物理复核", "sim-to-sim，不冒充真机"]),
            ("全流程", ["3 类豆腐 × N 次 pick-place", "随机位置/姿态/障碍"]),
            ("对比评估", ["baseline vs 学习", "成功率/时间/峰值力/破损率"]),
            ("工程化", ["pytest + CI + 配置管理", "中文注释 + 复现脚本"]),
            ("发布", ["README/架构/数据卡/模型卡", "报告 + 图表 + 演示视频"]),
        ],
    },
]

INPUTS = [
    ("输入 A", "#0EA5E9", "论文：iCANN 本构",
     ["108 组约束压缩 · 3 类豆腐", "水含量特征网络 · 弹性/非平衡/耗散势"]),
    ("输入 B", "#F59E0B", "Zenodo 16993236",
     ["原始力-位移曲线 + 预测数据", "JAX 训练代码与权重"]),
    ("输入 C", "#10B981", "前期调研：SoMA 等",
     ["神经代理 · 力驱动 · 快速 rollout", "PhysTwin / PhysCoRe 对比路线"]),
]

VALIDATION = [
    "V0 实验锚点：108 条曲线 → 本构标定 + 测试集",
    "V1 本构参考：iCANN 前向 → 方块/夹持的虚拟真值",
    "V2 全物理：iCANN-FEM + MuJoCo 接触 + 机械臂 → 策略复核",
    "V3 真机：厨房秤/相机协议，列入后续，不冒充本期",
]

ENGINEERING = [
    "可读：类型注解 + 中文物理注释 + 小模块",
    "可扩展：Material/Gripper/Controller/Surrogate 接口",
    "可移植：配置化、相对路径、CPU/GPU 回退、锁版本",
    "可靠：固定种子、pytest/CI、JSONL 日志 + 知识库",
    "可复现：配置哈希、数据/模型版本、artifacts、一键复现",
    "交付完整：脚本/配置/日志/渲染/验收单/README/ADR",
]

CONFIRMED = (
    "当前方案：Panda + Fin Ray 主夹爪（待确认）/ Hand-E 对照；双场景；"
    "GNN 代理 + MPC/残差 RL；参数重实现。"
)


def esc(s: str) -> str:
    return escape(s, quote=True)


def text(x, y, s, size=12, fill=INK, weight="400", anchor="start", extra=""):
    return (
        f'<text x="{x}" y="{y}" font-family="{FONT}" font-size="{size}" '
        f'fill="{fill}" font-weight="{weight}" text-anchor="{anchor}" {extra}>'
        f"{esc(s)}</text>"
    )


def multiline(x, y, lines, size=11, fill=MUTED, leading=18, weight="400"):
    out = []
    for i, line in enumerate(lines):
        out.append(text(x, y + i * leading, line, size, fill, weight))
    return "".join(out)


def svg_document() -> str:
    p = []
    p.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
        f'viewBox="0 0 {W} {H}">'
    )
    p.append(f"<title>豆腐抓取 MuJoCo 仿真技术路线 v0.2</title>")
    p.append("<defs>")
    p.append(
        '<filter id="shadow" x="-12%" y="-12%" width="124%" height="124%">'
        '<feDropShadow dx="0" dy="1" stdDeviation="2.2" flood-color="#0F172A" '
        'flood-opacity="0.10"/></filter>'
    )
    p.append(
        '<marker id="arrow" viewBox="0 0 10 10" refX="8.5" refY="5" '
        'markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        '<path d="M0,0 L10,5 L0,10 Z" fill="#64748B"/></marker>'
    )
    p.append(
        '<marker id="arrow-soft" viewBox="0 0 10 10" refX="8.5" refY="5" '
        'markerWidth="5" markerHeight="5" orient="auto-start-reverse">'
        '<path d="M0,0 L10,5 L0,10 Z" fill="#CBD5E1"/></marker>'
    )
    p.append(
        '<marker id="arrow-violet" viewBox="0 0 10 10" refX="8.5" refY="5" '
        'markerWidth="5" markerHeight="5" orient="auto-start-reverse">'
        '<path d="M0,0 L10,5 L0,10 Z" fill="#7C3AED"/></marker>'
    )
    p.append(
        '<linearGradient id="bg" x1="0" y1="0" x2="0" y2="1">'
        '<stop offset="0" stop-color="#FFFFFF"/><stop offset="1" stop-color="#F8FAFC"/>'
        "</linearGradient>"
    )
    p.append("</defs>")
    p.append(f'<rect width="{W}" height="{H}" fill="url(#bg)"/>')

    # ---- header -----------------------------------------------------------
    p.append(text(40, 56, "豆腐抓取 MuJoCo 仿真 · 技术路线", 30, INK, "700"))
    p.append(
        '<g><rect x="676" y="34" width="132" height="26" rx="13" fill="#EEF2FF" '
        'stroke="#C7D2FE"/></g>'
    )
    p.append(text(742, 52, "v0.3 · P1 已验收", 11, "#4338CA", "600", "middle"))
    p.append(
        text(
            40,
            84,
            "依据 Boes et al., JMPS 2026 + Zenodo 16993236 ｜ Tofu Grab-Sim / MuJoCo 4.0.1 ｜ "
            "按 Q1–Q5 更新：Panda + Fin Ray 主夹爪（待确认）；双场景；GNN + MPC/残差 RL",
            12.2,
            MUTED,
        )
    )

    # legend
    legend = [
        ("实线", "主流程", "#64748B", False),
        ("虚线", "数据/模型反馈", "#7C3AED", True),
        ("◆", "评审门禁 Gate", "#F59E0B", False),
        ("①②③", "对应你的三步", "#4338CA", False),
    ]
    lx, ly = 1206, 49
    for i, (sym, label, color, dashed) in enumerate(legend):
        x = lx + (i % 2) * 300
        y = ly + (i // 2) * 27
        if dashed:
            p.append(
                f'<line x1="{x}" y1="{y}" x2="{x+26}" y2="{y}" stroke="{color}" '
                'stroke-width="2" stroke-dasharray="5 4"/>'
            )
        elif sym in ("◆", "①②③"):
            p.append(text(x, y + 4, sym, 12, color, "700"))
        else:
            p.append(
                f'<line x1="{x}" y1="{y}" x2="{x+26}" y2="{y}" stroke="{color}" '
                'stroke-width="2"/>'
            )
        p.append(text(x + 34, y + 4, label, 10.5, MUTED))

    # ---- inputs -----------------------------------------------------------
    for i, (tag, color, title, lines) in enumerate(INPUTS):
        x = 40 + i * 580
        y = 118
        p.append(
            f'<g filter="url(#shadow)"><rect x="{x}" y="{y}" width="560" height="120" '
            'rx="12" fill="#FFFFFF" stroke="#E2E8F0"/></g>'
        )
        p.append(
            f'<path d="M{x+12},{y} H{x+548} Q{x+560},{y} {x+560},{y+12} V{y+6} H{x} '
            f'V{y+12} Q{x},{y} {x+12},{y} Z" fill="{color}"/>'
        )
        p.append(
            f'<rect x="{x+560-86}" y="{y+14}" width="74" height="20" rx="10" '
            f'fill="{color}" opacity="0.12"/>'
        )
        p.append(text(x + 560 - 49, y + 28.5, tag, 9.5, color, "700", "middle"))
        p.append(text(x + 18, y + 40, title, 16, INK, "700"))
        p.append(multiline(x + 18, y + 68, lines, 11.2, MUTED, 19))

    # bus into P0
    bus_y = 256
    p.append(
        f'<path d="M320,238 V{bus_y} M900,238 V{bus_y} M1480,238 V{bus_y} '
        f'M320,{bus_y} H1480 M900,{bus_y} V263" '
        f'fill="none" stroke="#CBD5E1" stroke-width="1.4"/>'
    )
    p.append('<path d="M894,261 L900,269 L906,261 Z" fill="#94A3B8"/>')
    for cx in (320, 900, 1480):
        p.append(f'<circle cx="{cx}" cy="238" r="3" fill="#CBD5E1"/>')

    # ---- lanes ------------------------------------------------------------
    for li, lane in enumerate(LANES):
        y = LANE_Y0 + li * (LANE_H + LANE_GAP)
        color = lane["color"]
        # band
        p.append(
            f'<rect x="{LANE_X}" y="{y}" width="{LANE_W}" height="{LANE_H}" rx="14" '
            'fill="#F8FAFC" stroke="#E2E8F0"/>'
        )
        # left accent
        p.append(
            f'<path d="M{LANE_X+14},{y} H{LANE_X+6} Q{LANE_X},{y} {LANE_X},{y+14} '
            f'V{y+LANE_H-14} Q{LANE_X},{y+LANE_H} {LANE_X+6},{y+LANE_H} H{LANE_X+14} Z" '
            f'fill="{color}"/>'
        )
        # label
        p.append(text(LANE_X + 20, y + 46, lane["code"], 25, color, "800"))
        p.append(text(LANE_X + 20, y + 73, lane["name"], 13.5, INK, "700"))
        p.append(text(LANE_X + 20, y + 96, "产出", 8.5, FAINT, "700"))
        p.append(multiline(LANE_X + 20, y + 112, lane["out"], 9.2, MUTED, 13))

        # gate chip
        gx, gw = 1424, 196
        p.append(
            f'<rect x="{gx}" y="{y+8}" width="{gw}" height="22" rx="11" '
            'fill="#FFFBEB" stroke="#FCD34D"/>'
        )
        p.append(text(gx + 10, y + 23, "◆ " + lane["gate"], 9.8, "#92400E", "600"))

        # cards
        for ci, (title, lines) in enumerate(lane["cards"]):
            cx = CARD_X0 + ci * CARD_STEP
            cy = y + 30
            p.append(
                f'<g filter="url(#shadow)"><rect x="{cx}" y="{cy}" width="{CARD_W}" '
                f'height="{CARD_H}" rx="10" fill="#FFFFFF" stroke="{BORDER}"/></g>'
            )
            p.append(
                f'<path d="M{cx+10},{cy} H{cx+4} Q{cx},{cy} {cx},{cy+4} '
                f'V{cy+CARD_H-4} Q{cx},{cy+CARD_H} {cx+4},{cy+CARD_H} H{cx+10} Z" '
                f'fill="{color}"/>'
            )
            p.append(text(cx + 14, cy + 25, title, 14, INK, "700"))
            p.append(
                text(cx + CARD_W - 12, cy + 23, f"{ci+1:02d}", 9, "#CBD5E1", "700", "end")
            )
            p.append(multiline(cx + 14, cy + 49, lines, 10.6, MUTED, 17))

            # arrow to next card
            if ci < len(lane["cards"]) - 1:
                ax1 = cx + CARD_W + 3
                ax2 = cx + CARD_W + 20
                ay = cy + CARD_H / 2
                p.append(
                    f'<line x1="{ax1}" y1="{ay}" x2="{ax2}" y2="{ay}" stroke="#CBD5E1" '
                    'stroke-width="1.6" marker-end="url(#arrow-soft)"/>'
                )

        # down arrow in the gap to next lane
        if li < len(LANES) - 1:
            gy1 = y + LANE_H
            gy2 = y + LANE_H + LANE_GAP
            p.append(
                f'<line x1="900" y1="{gy1+1}" x2="900" y2="{gy2-1}" stroke="#94A3B8" '
                'stroke-width="2" marker-end="url(#arrow)"/>'
            )

    # ---- feedback loop in the right gutter --------------------------------
    def lane_mid(i):
        return LANE_Y0 + i * (LANE_H + LANE_GAP) + LANE_H / 2

    p3_mid, p4_mid = lane_mid(3), lane_mid(4)
    # data: P3 -> P4
    p.append(
        f'<path d="M1636,{p3_mid} H1652 V{p4_mid-32} " fill="none" stroke="#7C3AED" '
        'stroke-width="1.8" stroke-dasharray="6 5" marker-end="url(#arrow-violet)"/>'
    )
    # model: P4 -> P3
    p.append(
        f'<path d="M1692,{p4_mid} V{p3_mid+32}" fill="none" stroke="#7C3AED" '
        'stroke-width="1.8" stroke-dasharray="6 5" marker-end="url(#arrow-violet)"/>'
    )
    p.append(
        f'<text x="1664" y="{(p3_mid + p4_mid) / 2 - 20}" font-family="{FONT}" '
        f'font-size="9.5" fill="#6D28D9" text-anchor="middle" '
        f'transform="rotate(-90 1664 {(p3_mid + p4_mid) / 2 - 20})">训练数据</text>'
    )
    p.append(
        f'<text x="1706" y="{(p3_mid + p4_mid) / 2 + 20}" font-family="{FONT}" '
        f'font-size="9.5" fill="#6D28D9" text-anchor="middle" '
        f'transform="rotate(-90 1706 {(p3_mid + p4_mid) / 2 + 20})">代理/策略</text>'
    )

    # ---- footer -----------------------------------------------------------
    fy = 1282
    p.append(
        f'<g filter="url(#shadow)"><rect x="40" y="{fy}" width="880" height="200" rx="14" '
        'fill="#FFFFFF" stroke="#E2E8F0"/></g>'
    )
    p.append(text(62, fy + 30, "验证层级（没有真机数据时）", 13, "#0F766E", "700"))
    for i, item in enumerate(VALIDATION):
        p.append(f'<circle cx="66" cy="{fy + 55 + i * 25}" r="3" fill="#5EEAD4"/>')
        p.append(text(78, fy + 59 + i * 25, item, 9.8, MUTED))
    p.append(
        text(
            78,
            fy + 172,
            "原则：方块/夹持结果属于外推，报告里单独标注，不和实验曲线混为一谈。",
            9.5,
            "#0F766E",
        )
    )

    p.append(
        f'<g filter="url(#shadow)"><rect x="940" y="{fy}" width="860" height="200" rx="14" '
        'fill="#FFFFFF" stroke="#E2E8F0"/></g>'
    )
    p.append(text(962, fy + 30, "工程质量基线（贯穿 P0–P5）", 13, "#4338CA", "700"))
    for i, q in enumerate(ENGINEERING):
        p.append(f'<circle cx="966" cy="{fy + 55 + i * 18}" r="3" fill="#A5B4FC"/>')
        p.append(text(978, fy + 58 + i * 18, q, 9.4, MUTED))
    p.append(text(962, fy + 166, CONFIRMED, 9.2, "#4338CA", "600"))

    p.append(text(40, H - 12, "v0.3 · 2026-11-28 · P1：iCANN-FEM 30% 接触压缩 + 三豆腐 PBR/应力渲染", 9, FAINT))
    p.append("</svg>")
    return "".join(p)


def drawio_document() -> str:
    """生成 draw.io 可编辑文件（与 SVG 同一套坐标）。"""
    cells = []

    def vertex(cid, value, x, y, w, h, style):
        cells.append(
            f'<mxCell id="{cid}" value="{esc(value)}" style="{style}" vertex="1" parent="1">'
            f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>'
        )

    def edge(cid, source, target, style, points=None):
        geo = '<mxGeometry relative="1" as="geometry">'
        if points:
            geo += '<Array as="points">'
            for px, py in points:
                geo += f'<mxPoint x="{px}" y="{py}"/>'
            geo += "</Array>"
        geo += "</mxGeometry>"
        cells.append(
            f'<mxCell id="{cid}" style="{style}" edge="1" parent="1" source="{source}" '
            f'target="{target}">{geo}</mxCell>'
        )

    card_style = (
        "rounded=1;whiteSpace=wrap;html=1;fillColor=#FFFFFF;strokeColor=#CBD5E1;"
        "align=left;verticalAlign=top;spacingLeft=16;spacingTop=8;fontSize=12;"
        "fontColor=#0F172A;"
    )
    lane_style = "rounded=1;whiteSpace=wrap;html=1;fillColor=#F8FAFC;strokeColor=#E2E8F0;"
    gate_style = (
        "rounded=1;whiteSpace=wrap;html=1;fillColor=#FFFBEB;strokeColor=#FCD34D;"
        "fontColor=#92400E;fontSize=9;"
    )

    # header
    vertex("title", "<b>豆腐抓取 MuJoCo 仿真 · 技术路线</b>", 40, 22, 620, 44,
           "text;html=1;align=left;verticalAlign=middle;fontSize=26;fontColor=#0F172A;")
    vertex("subtitle",
           "依据 Boes et al., JMPS 2026 + Zenodo 16993236 ｜ Tofu Grab-Sim / MuJoCo 4.0.1 ｜ "
           "目标：三类豆腐力控夹取与闭环重跑",
           40, 66, 1100, 24,
           "text;html=1;align=left;verticalAlign=middle;fontSize=11;fontColor=#475569;")

    # inputs
    for i, (tag, color, title, lines) in enumerate(INPUTS):
        x = 40 + i * 580
        vertex(f"in{i}", "", x, 118, 560, 120,
               f"rounded=1;whiteSpace=wrap;html=1;fillColor=#FFFFFF;strokeColor=#E2E8F0;"
               f"strokeWidth=1;")
        body = f"<b>{esc(title)}</b><br><font style='font-size:10px;color:#475569'>" + \
               "<br>".join(esc(v) for v in lines) + "</font>"
        vertex(f"in{i}t", body, x + 14, 138, 540, 92,
               "text;html=1;align=left;verticalAlign=top;fontSize=14;fontColor=#0F172A;")
        vertex(f"in{i}tag", tag, x + 470, 128, 74, 20,
               f"rounded=1;html=1;fillColor={color};fontColor=#FFFFFF;fontSize=9;")

    # lanes
    for li, lane in enumerate(LANES):
        y = LANE_Y0 + li * (LANE_H + LANE_GAP)
        color = lane["color"]
        vertex(f"lane{li}", "", LANE_X, y, LANE_W, LANE_H, lane_style)
        vertex(f"lane{li}code", lane["code"], LANE_X + 14, y + 20, 70, 34,
               f"text;html=1;align=left;fontSize=20;fontStyle=1;fontColor={color};")
        vertex(f"lane{li}name", lane["name"], LANE_X + 14, y + 56, 150, 22,
               "text;html=1;align=left;fontSize=12;fontStyle=1;fontColor=#0F172A;")
        vertex(f"lane{li}out", "产出：" + " / ".join(lane["out"]),
               LANE_X + 14, y + 96, 150, 40,
               "text;html=1;align=left;verticalAlign=top;fontSize=8;fontColor=#64748B;")
        vertex(f"gate{li}", "◆ " + lane["gate"], 1424, y + 8, 196, 22, gate_style)

        for ci, (title, lines) in enumerate(lane["cards"]):
            cx = CARD_X0 + ci * CARD_STEP
            cy = y + 30
            body = (
                f"<b>{esc(title)}</b><br>"
                f"<font style='font-size:10px;color:#475569'>"
                + "<br>".join(esc(v) for v in lines)
                + "</font>"
            )
            vertex(f"c{li}_{ci}", body, cx, cy, CARD_W, CARD_H, card_style)
            if ci:
                edge(
                    f"e{li}_{ci}",
                    f"c{li}_{ci-1}",
                    f"c{li}_{ci}",
                    "edgeStyle=orthogonalEdgeStyle;rounded=1;html=1;endArrow=block;"
                    "endSize=4;strokeColor=#CBD5E1;exitX=1;exitY=0.5;entryX=0;entryY=0.5;",
                )

    # lane-to-lane tiny arrows
    for li in range(len(LANES) - 1):
        y1 = LANE_Y0 + li * (LANE_H + LANE_GAP) + LANE_H
        vertex(f"gap{li}", "", 896, y1, 8, LANE_GAP,
               "text;html=1;align=center;verticalAlign=middle;fontSize=10;fontColor=#64748B;")
        cells.append(
            f'<mxCell id="gaparrow{li}" value="▼" style="text;html=1;align=center;'
            f'verticalAlign=middle;fontSize=9;fontColor=#64748B;" vertex="1" parent="1">'
            f'<mxGeometry x="892" y="{y1-1}" width="16" height="{LANE_GAP+2}" as="geometry"/>'
            f"</mxCell>"
        )

    # feedback free edges (draw.io supports edges without source/target via points)
    p3_mid = LANE_Y0 + 3 * (LANE_H + LANE_GAP) + LANE_H / 2
    p4_mid = LANE_Y0 + 4 * (LANE_H + LANE_GAP) + LANE_H / 2
    cells.append(
        '<mxCell id="fbdata" style="endArrow=block;html=1;dashed=1;strokeColor=#7C3AED;'
        'strokeWidth=1.5;endSize=5;" edge="1" parent="1"><mxGeometry relative="1" '
        f'as="geometry"><mxPoint x="1652" y="{p3_mid}" as="sourcePoint"/>'
        f'<mxPoint x="1652" y="{p4_mid-32}" as="targetPoint"/></mxGeometry></mxCell>'
    )
    cells.append(
        '<mxCell id="fbmodel" style="endArrow=block;html=1;dashed=1;strokeColor=#7C3AED;'
        'strokeWidth=1.5;endSize=5;" edge="1" parent="1"><mxGeometry relative="1" '
        f'as="geometry"><mxPoint x="1692" y="{p4_mid}" as="sourcePoint"/>'
        f'<mxPoint x="1692" y="{p3_mid+32}" as="targetPoint"/></mxGeometry></mxCell>'
    )
    vertex("fblabel1", "训练数据", 1658, p3_mid - 40, 18, 80,
           "text;html=1;align=center;verticalAlign=middle;fontSize=8;fontColor=#6D28D9;"
           "rotation=-90;")
    vertex("fblabel2", "代理/策略", 1698, p4_mid - 40, 18, 80,
           "text;html=1;align=center;verticalAlign=middle;fontSize=8;fontColor=#6D28D9;"
           "rotation=-90;")
    vertex("fbnote",
           "虚线反馈：P3 夹取数据 → P4 训练；P4 代理/策略 → P3 控制；代理加速 → P5 闭环",
           1206, 1250, 600, 22,
           "text;html=1;align=right;fontSize=9;fontColor=#6D28D9;")

    # footer
    vertex("riskbox", "", 40, 1282, 880, 200,
           "rounded=1;whiteSpace=wrap;html=1;fillColor=#FFFFFF;strokeColor=#E2E8F0;")
    risk = "<b><font color='#0F766E'>验证层级（没有真机数据时）</font></b><br>" + \
           "<br>".join("• " + esc(r) for r in VALIDATION)
    vertex("risktext", risk, 60, 1296, 844, 168,
           "text;html=1;align=left;verticalAlign=top;fontSize=9;fontColor=#475569;")
    vertex("qbox", "", 940, 1282, 860, 200,
           "rounded=1;whiteSpace=wrap;html=1;fillColor=#FFFFFF;strokeColor=#E2E8F0;")
    qs = "<b><font color='#4338CA'>工程质量基线（贯穿 P0–P5）</font></b><br>" + \
         "<br>".join("• " + esc(q) for q in ENGINEERING) + \
         f"<br><br><b><font color='#4338CA'>{esc(CONFIRMED)}</font></b>"
    vertex("qtext", qs, 960, 1296, 824, 168,
           "text;html=1;align=left;verticalAlign=top;fontSize=9;fontColor=#475569;")

    xml = (
        '<mxfile host="app.diagrams.net" version="24.7.17">'
        '<diagram id="tofu-workflow" name="技术路线 v0.1">'
        f'<mxGraphModel dx="{W}" dy="{H}" grid="1" gridSize="10" guides="1" '
        f'tooltips="1" connect="1" arrows="1" fold="1" page="1" pageScale="1" '
        f'pageWidth="{W}" pageHeight="{H}" math="0" shadow="0">'
        "<root><mxCell id=\"0\"/><mxCell id=\"1\" parent=\"0\"/>"
        + "".join(cells)
        + "</root></mxGraphModel></diagram></mxfile>"
    )
    return xml


def main():
    svg = svg_document()
    svg_path = OUT / "tofu_grasp_workflow_v0.3.svg"
    svg_path.write_text(svg, encoding="utf-8")

    html = (
        "<!DOCTYPE html><html lang='zh-CN'><head><meta charset='utf-8'>"
        "<title>豆腐抓取 MuJoCo 技术路线 v0.2</title>"
        "<style>html,body{margin:0;padding:0;background:#fff}svg{display:block}</style>"
        "</head><body>" + svg + "</body></html>"
    )
    (OUT / "preview.html").write_text(html, encoding="utf-8")

    drawio_path = OUT / "tofu_grasp_workflow_v0.3.drawio"
    drawio_path.write_text(drawio_document(), encoding="utf-8")
    print("wrote", svg_path)
    print("wrote", drawio_path)


if __name__ == "__main__":
    main()
