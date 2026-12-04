# -*- coding: utf-8 -*-
"""用 Pillow 把技术路线图渲染成 PNG（不依赖浏览器）。

SVG/draw.io 仍是可编辑源；本脚本只负责生成汇报用位图。
运行:  python tools/render_workflow_png.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render_workflow as rw  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "00_workflow"

W, H = rw.W, rw.H
# 可选：本地字体路径通过环境变量提供，不写入仓库。
# export TOFU_FONT_REG=/path/to/font.ttf
FONT_REG = __import__("os").environ.get("TOFU_FONT_REG", "")
FONT_BOLD = __import__("os").environ.get("TOFU_FONT_BOLD", FONT_REG)
INK = "#0F172A"
MUTED = "#475569"
FAINT = "#94A3B8"
BORDER = "#E2E8F0"
WHITE = "#FFFFFF"

_font_cache: dict[tuple[int, bool], ImageFont.FreeTypeFont] = {}


def font(size: int, bold: bool = False):
    key = (size, bold)
    if key not in _font_cache:
        path = FONT_BOLD if bold else FONT_REG
        _font_cache[key] = ImageFont.truetype(path, size) if path else ImageFont.load_default()
    return _font_cache[key]


def mix(hex_color: str, other: str = "#FFFFFF", alpha: float = 0.12) -> str:
    a = hex_color.lstrip("#")
    b = other.lstrip("#")
    ca = tuple(int(a[i : i + 2], 16) for i in (0, 2, 4))
    cb = tuple(int(b[i : i + 2], 16) for i in (0, 2, 4))
    out = tuple(round(ca[i] * alpha + cb[i] * (1 - alpha)) for i in range(3))
    return "#%02X%02X%02X" % out


class Canvas:
    def __init__(self):
        self.img = Image.new("RGB", (W, H), WHITE)
        self.d = ImageDraw.Draw(self.img)

    def rr(self, x, y, w, h, r=10, fill=WHITE, outline=BORDER, width=1, shadow=False):
        if shadow:
            self.d.rounded_rectangle(
                [x + 1, y + 2, x + w + 1, y + h + 2], radius=r, fill="#E9EEF5"
            )
        self.d.rounded_rectangle(
            [x, y, x + w, y + h], radius=r, fill=fill, outline=outline, width=width
        )

    def text(self, x, y, s, size=12, fill=INK, bold=False, anchor="ls"):
        self.d.text((x, y), s, font=font(size, bold), fill=fill, anchor=anchor)

    def lines(self, x, y, lines, size=11, fill=MUTED, leading=18, bold=False):
        for i, line in enumerate(lines):
            self.text(x, y + i * leading, line, size, fill, bold)

    def line(self, pts, fill="#64748B", width=2, dash=None):
        width = max(1, int(round(width)))
        if dash:
            for (x1, y1), (x2, y2) in zip(pts, pts[1:]):
                self._dash(x1, y1, x2, y2, fill, width, dash)
        else:
            self.d.line(pts, fill=fill, width=width, joint="curve")

    def _dash(self, x1, y1, x2, y2, fill, width, dash):
        dx, dy = x2 - x1, y2 - y1
        length = math.hypot(dx, dy)
        if length == 0:
            return
        on, off = dash
        t = 0.0
        while t < length:
            a = t / length
            b = min((t + on) / length, 1.0)
            self.d.line(
                [x1 + dx * a, y1 + dy * a, x1 + dx * b, y1 + dy * b],
                fill=fill,
                width=width,
            )
            t += on + off

    def arrow(self, x1, y1, x2, y2, fill="#64748B", width=1.8, head=7, dash=None):
        self.line([(x1, y1), (x2, y2)], fill, width, dash)
        ang = math.atan2(y2 - y1, x2 - x1)
        p1 = (x2, y2)
        p2 = (x2 - head * math.cos(ang - 0.45), y2 - head * math.sin(ang - 0.45))
        p3 = (x2 - head * math.cos(ang + 0.45), y2 - head * math.sin(ang + 0.45))
        self.d.polygon([p1, p2, p3], fill=fill)

    def rotated_text(self, x, y, s, size, fill, angle=-90):
        f = font(size)
        bbox = self.d.textbbox((0, 0), s, font=f, anchor="ls")
        w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
        layer = Image.new("RGBA", (w + 8, h + 8), (0, 0, 0, 0))
        d2 = ImageDraw.Draw(layer)
        d2.text((4, h + 2), s, font=f, fill=fill, anchor="ls")
        layer = layer.rotate(angle, expand=True)
        self.img.paste(layer, (int(x - layer.width / 2), int(y - layer.height / 2)), layer)


def draw_header(c: Canvas):
    c.text(40, 56, "豆腐抓取 MuJoCo 仿真 · 技术路线", 30, INK, True)
    c.rr(676, 34, 132, 26, 13, "#EEF2FF", "#C7D2FE")
    c.text(742, 52, "v0.3 · P1 已验收", 11, "#4338CA", True, "ms")
    c.text(
        40,
        84,
        "依据 Boes et al., JMPS 2026 + Zenodo 16993236 ｜ Tofu Grab-Sim / MuJoCo 4.0.1 ｜ "
        "已按 Q1–Q5 更新：Panda + Fin Ray 主夹爪；双场景；GNN + MPC/残差 RL",
        12.2,
        MUTED,
    )

    legend = [
        ("实线", "主流程", "#64748B", "line"),
        ("虚线", "数据/模型反馈", "#7C3AED", "dash"),
        ("◆", "评审门禁 Gate", "#F59E0B", "sym"),
        ("①②③", "对应你的三步", "#4338CA", "sym"),
    ]
    for i, (sym, label, color, kind) in enumerate(legend):
        x = 1206 + (i % 2) * 300
        y = 49 + (i // 2) * 27
        if kind == "line":
            c.line([(x, y), (x + 26, y)], color, 2)
        elif kind == "dash":
            c.line([(x, y), (x + 26, y)], color, 2, dash=(5, 4))
        else:
            c.text(x, y + 4, sym, 12, color, True)
        c.text(x + 34, y + 4, label, 10.5, MUTED)


def draw_inputs(c: Canvas):
    for i, (tag, color, title, lines) in enumerate(rw.INPUTS):
        x, y = 40 + i * 580, 118
        c.rr(x, y, 560, 120, 12, WHITE, "#E2E8F0", shadow=True)
        # top accent
        c.rr(x, y, 560, 7, 4, color, color)
        c.d.rectangle([x, y + 5, x + 560, y + 8], fill=WHITE)
        c.rr(x + 560 - 86, y + 14, 74, 20, 10, mix(color, "#FFFFFF", 0.14), mix(color, "#FFFFFF", 0.14))
        c.text(x + 560 - 49, y + 28.5, tag, 9.5, color, True, "mm")
        c.text(x + 18, y + 40, title, 16, INK, True)
        c.lines(x + 18, y + 68, lines, 11.2, MUTED, 19)


def draw_bus(c: Canvas):
    y = 256
    for cx in (320, 900, 1480):
        c.line([(cx, 238), (cx, y)], "#CBD5E1", 1.5)
        c.d.ellipse([cx - 3, 238 - 3, cx + 3, 238 + 3], fill="#CBD5E1")
    c.line([(320, y), (1480, y)], "#CBD5E1", 1.5)
    c.arrow(900, y, 900, 267, "#94A3B8", 1.5, 7)


def draw_lanes(c: Canvas):
    for li, lane in enumerate(rw.LANES):
        y = rw.LANE_Y0 + li * (rw.LANE_H + rw.LANE_GAP)
        color = lane["color"]
        c.rr(rw.LANE_X, y, rw.LANE_W, rw.LANE_H, 14, "#F8FAFC", "#E2E8F0")
        c.rr(rw.LANE_X, y + 10, 6, rw.LANE_H - 20, 3, color, color)
        c.text(rw.LANE_X + 20, y + 46, lane["code"], 25, color, True)
        c.text(rw.LANE_X + 20, y + 73, lane["name"], 13.5, INK, True)
        c.text(rw.LANE_X + 20, y + 96, "产出", 8.5, FAINT, True)
        c.lines(rw.LANE_X + 20, y + 112, lane["out"], 9.2, MUTED, 13)

        # gate chip
        gx, gw = 1424, 196
        c.rr(gx, y + 8, gw, 22, 11, "#FFFBEB", "#FCD34D")
        c.text(gx + 10, y + 23, "◆ " + lane["gate"], 9.8, "#92400E", True)

        for ci, (title, lines) in enumerate(lane["cards"]):
            cx, cy = rw.CARD_X0 + ci * rw.CARD_STEP, y + 30
            c.rr(cx, cy, rw.CARD_W, rw.CARD_H, 10, WHITE, BORDER, shadow=True)
            c.rr(cx, cy + 8, 5, rw.CARD_H - 16, 2.5, color, color)
            c.text(cx + 14, cy + 25, title, 14, INK, True)
            c.text(cx + rw.CARD_W - 12, cy + 23, f"{ci + 1:02d}", 9, "#CBD5E1", True, "rs")
            c.lines(cx + 14, cy + 49, lines, 10.6, MUTED, 17)
            if ci < len(lane["cards"]) - 1:
                ax1, ax2, ay = cx + rw.CARD_W + 3, cx + rw.CARD_W + 20, cy + rw.CARD_H / 2
                c.arrow(ax1, ay, ax2, ay, "#CBD5E1", 1.6, 6)

        if li < len(rw.LANES) - 1:
            gy1 = y + rw.LANE_H
            c.arrow(900, gy1 + 1, 900, gy1 + rw.LANE_GAP - 1, "#94A3B8", 2, 7)


def draw_feedback(c: Canvas):
    def mid(i):
        return rw.LANE_Y0 + i * (rw.LANE_H + rw.LANE_GAP) + rw.LANE_H / 2

    p3, p4 = mid(3), mid(4)
    c.arrow(1636, p3, 1652, p4 - 32, "#7C3AED", 1.8, 6, dash=(6, 5))
    c.arrow(1692, p4, 1692, p3 + 32, "#7C3AED", 1.8, 6, dash=(6, 5))
    c.rotated_text(1664, (p3 + p4) / 2 - 20, "训练数据", 9.5, "#6D28D9")
    c.rotated_text(1706, (p3 + p4) / 2 + 20, "代理/策略", 9.5, "#6D28D9")


def draw_footer(c: Canvas):
    fy = 1282
    c.rr(40, fy, 880, 200, 14, WHITE, "#E2E8F0", shadow=True)
    c.text(62, fy + 30, "验证层级（没有真机数据时）", 13, "#0F766E", True)
    for i, item in enumerate(rw.VALIDATION):
        cy = fy + 55 + i * 25
        c.d.ellipse([63, cy - 3, 69, cy + 3], fill="#5EEAD4")
        c.text(78, fy + 59 + i * 25, item, 9.8, MUTED)
    c.text(
        78,
        fy + 172,
        "原则：方块/夹持结果属于外推，报告里单独标注，不和实验曲线混为一谈。",
        9.5,
        "#0F766E",
    )

    c.rr(940, fy, 860, 200, 14, WHITE, "#E2E8F0", shadow=True)
    c.text(962, fy + 30, "工程质量基线（贯穿 P0–P5）", 13, "#4338CA", True)
    for i, q in enumerate(rw.ENGINEERING):
        cy = fy + 55 + i * 18
        c.d.ellipse([963, cy - 3, 969, cy + 3], fill="#A5B4FC")
        c.text(978, fy + 58 + i * 18, q, 9.4, MUTED)
    c.text(962, fy + 166, rw.CONFIRMED, 9.2, "#4338CA", True)

    c.text(40, H - 12, "v0.3 · 2026-11-28 · P1：iCANN-FEM 30% 接触压缩 + 三豆腐 PBR/应力渲染", 9, FAINT)


def main():
    c = Canvas()
    draw_header(c)
    draw_inputs(c)
    draw_bus(c)
    draw_lanes(c)
    draw_feedback(c)
    draw_footer(c)
    path = OUT / "tofu_grasp_workflow_v0.3.png"
    c.img.save(path, "PNG")
    print("wrote", path)


if __name__ == "__main__":
    main()
