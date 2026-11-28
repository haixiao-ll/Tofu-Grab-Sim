# -*- coding: utf-8 -*-
"""PBR 豆腐外观 + 应力云图双面板渲染（PyVista）。

- 左：暖白/米黄 PBR 豆腐；
- 右：逐顶点 S33 应力云图；
- 输出 combined_*.png / combined.gif / comparison。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pyvista as pv
from PIL import Image, ImageDraw

pv.OFF_SCREEN = True

TOFU_RGB = {
    "silken": (250, 244, 226),
    "firm": (244, 220, 168),
    "extrafirm": (232, 198, 140),
}


def surface_from_tets(elems: np.ndarray):
    faces = {}
    for tet in elems:
        a, b, c, d = map(int, tet)
        for tri in ((a, b, c), (a, b, d), (a, c, d), (b, c, d)):
            key = tuple(sorted(tri))
            if key in faces:
                faces[key] = None
            else:
                faces[key] = tri
    return [v for v in faces.values() if v is not None]


def vertex_stress(x, pk2, elems, norm):
    s = pk2[:, 2, 2] * norm
    vals = np.zeros(len(x)); cnt = np.zeros(len(x))
    for tet, si in zip(elems, s):
        vals[tet] += si; cnt[tet] += 1
    cnt[cnt == 0] = 1
    return vals / cnt


def make_mesh(pts, faces, s33, tofu):
    mesh = pv.PolyData(pts, faces)
    mesh["S33"] = s33
    return mesh


def add_scene(pl, zt):
    top = pv.Box(bounds=(-5, 5, -5, 5, zt, zt + 1.0))
    bot = pv.Box(bounds=(-6, 6, -6, 6, -1.0, 0.0))
    pl.add_mesh(top, color="#8c9199", pbr=True, metallic=0.65, roughness=0.32)
    pl.add_mesh(bot, color="#8c9199", pbr=True, metallic=0.65, roughness=0.32)
    pl.add_mesh(pv.Plane(center=(0, 0, -1.05), direction=(0, 0, 1), i_size=70, j_size=70),
                color="#2a2f36", pbr=True, metallic=0.0, roughness=0.9)
    pl.add_light(pv.Light(position=(40, -40, 60), intensity=0.8))
    pl.add_light(pv.Light(position=(-30, 20, 30), intensity=0.3))
    pl.camera.position = (28, -34, 24)
    pl.camera.focal_point = (0, 0, 4.0)
    pl.camera.up = (0, 0, 1)
    pl.camera.zoom(1.05)
    pl.enable_ssao(radius=0.8, bias=0.02, kernel_size=32)
    pl.enable_anti_aliasing("msaa")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--traj", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--tofu", default="silken", choices=list(TOFU_RGB))
    p.add_argument("--strain", type=float, default=0.30)
    p.add_argument("--fps", type=int, default=10)
    p.add_argument("--stride", type=int, default=1)
    a = p.parse_args()

    z = np.load(a.traj)
    xs, pks, ztop, elems, norm = z["x"], z["PK2"], z["ztop"], z["elems"].astype(int), float(z["norm"])
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tris = surface_from_tets(elems)
    faces = np.hstack([[3, *t] for t in tris]).astype(np.int64)

    all_s = np.asarray([vertex_stress(xs[i], pks[i], elems, norm) for i in range(len(xs))])
    clim = (float(np.min(all_s)), 0.0)
    idxs = list(range(0, len(xs), a.stride))
    if idxs[-1] != len(xs) - 1:
        idxs.append(len(xs) - 1)

    for i in idxs:
        pct = 100.0 * a.strain * i / max(len(xs) - 1, 1)
        pts = xs[i] * 1000.0
        mesh = make_mesh(pts, faces, all_s[i], a.tofu)
        zt = float(ztop[i]) * 1000.0

        pl = pv.Plotter(off_screen=True, window_size=(760, 760))
        pl.set_background("#181b20")
        rgb = np.asarray(TOFU_RGB[a.tofu], dtype=float) / 255.0
        pl.add_mesh(mesh, color=rgb, pbr=True, metallic=0.0, roughness=0.8, diffuse=0.9, specular=0.1, smooth_shading=True)
        add_scene(pl, zt)
        pl.add_text(f"{a.tofu} tofu  compression {pct:.0f}%", position="upper_left",
                    color="#f5e8cf", font_size=12)
        pl.screenshot(out / f"physical_{i:03d}.png")
        pl.close()

        pl = pv.Plotter(off_screen=True, window_size=(760, 760))
        pl.set_background("#181b20")
        pl.add_mesh(mesh, scalars="S33", cmap="turbo", clim=clim, pbr=True, metallic=0.0,
                    roughness=0.55, smooth_shading=True, show_scalar_bar=True,
                    scalar_bar_args={"title": "S33 (kPa)", "vertical": True,
                                     "position_x": 0.86, "position_y": 0.15})
        add_scene(pl, zt)
        pl.add_text(f"{a.tofu} tofu  compression {pct:.0f}%", position="upper_left",
                    color="#f5e8cf", font_size=12)
        pl.screenshot(out / f"stress_{i:03d}.png")
        pl.close()

        left = Image.open(out / f"physical_{i:03d}.png").convert("RGB")
        right = Image.open(out / f"stress_{i:03d}.png").convert("RGB")
        canvas = Image.new("RGB", (left.width + right.width, left.height + 28), (15, 15, 15))
        canvas.paste(left, (0, 28)); canvas.paste(right, (left.width, 28))
        dr = ImageDraw.Draw(canvas)
        dr.text((8, 6), f"{a.tofu}  |  PBR appearance", fill=(240, 230, 210))
        dr.text((left.width + 8, 6), "iCANN-FEM  |  S33 stress", fill=(240, 230, 210))
        canvas.save(out / f"combined_{i:03d}.png")

    frames = sorted(out.glob("combined_*.png"))
    imgs = [Image.open(f).convert("RGB") for f in frames]
    if imgs:
        imgs[0].save(out / "combined.gif", save_all=True, append_images=imgs[1:],
                     duration=max(30, int(1000 / max(a.fps, 1))), loop=0)
        before = Image.open(out / "combined_000.png").convert("RGB")
        after = imgs[-1]
        c = Image.new("RGB", (before.width, before.height * 2), (15, 15, 15))
        c.paste(before, (0, 0)); c.paste(after, (0, before.height))
        c.save(out / "comparison.png")


if __name__ == "__main__":
    raise SystemExit(main())
