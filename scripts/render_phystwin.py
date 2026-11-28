# -*- coding: utf-8 -*-
"""PhysTwin 风格效果图：带孔隙纹理 / 软阴影 / 景深 / S33 应力云图。

输入：contact30_path.py 的 trajectory.npz
输出：physical_*.png、stress_*.png、combined_*.png、combined.gif
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pyvista as pv
from PIL import Image, ImageDraw

pv.OFF_SCREEN = True

TOFU_RGB = {
    "silken": (250, 243, 224),
    "firm": (244, 220, 166),
    "extrafirm": (232, 198, 138),
}


def point_rgb(pts, tofu, seed=3):
    base = np.asarray(TOFU_RGB[tofu], dtype=float) / 255.0
    rng = np.random.default_rng(seed)
    shade = 1.0 + 0.012 * rng.normal(size=len(pts))
    pore = rng.random(len(pts)) < 0.012
    shade[pore] *= 0.93
    return np.clip(base[None, :] * shade[:, None], 0.0, 1.0)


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


def vertex_scalar(x, pk2, elems, norm):
    s = pk2[:, 2, 2] * norm
    vals = np.zeros(len(x)); cnt = np.zeros(len(x))
    for tet, si in zip(elems, s):
        vals[tet] += si; cnt[tet] += 1
    cnt[cnt == 0] = 1
    return vals / cnt


def tofu_texture(rgb):
    rng = np.random.default_rng(11)
    n = 1024
    base = np.zeros((n, n, 3), dtype=np.uint8)
    base[:] = rgb
    noise = rng.normal(0, 3.5, (n, n, 1))
    base = np.clip(base.astype(float) + noise, 0, 255).astype(np.uint8)
    # 细小孔隙/颗粒
    for _ in range(9000):
        x, y = rng.integers(0, n, 2)
        r = int(rng.integers(0, 3))
        y0, y1 = max(0, y - r), min(n, y + r + 1)
        x0, x1 = max(0, x - r), min(n, x + r + 1)
        base[y0:y1, x0:x1] = np.clip(
            base[y0:y1, x0:x1].astype(float) - rng.uniform(8, 26), 0, 255
        ).astype(np.uint8)
    return pv.Texture(base)


def make_mesh(pts, faces, scalar, value_name, rgb=None):
    mesh = pv.PolyData(pts, faces)
    mesh[value_name] = scalar
    if rgb is not None:
        mesh["RGB"] = (rgb * 255).astype(np.uint8)
    return mesh


def soft_shadow_texture(radius=5.0, size=512):
    yy, xx = np.mgrid[-1:1:complex(size), -1:1:complex(size)]
    rr = np.sqrt(xx ** 2 + yy ** 2)
    alpha = np.clip(1.0 - rr, 0.0, 1.0) ** 2 * 0.55
    img = np.zeros((size, size, 4), dtype=np.uint8)
    img[..., 3] = (alpha * 255).astype(np.uint8)
    return pv.Texture(img)


def add_set(pl, zt):
    top = pv.Box(bounds=(-5, 5, -5, 5, zt, zt + 1.0))
    bot = pv.Box(bounds=(-6, 6, -6, 6, -1.0, 0.0))
    pl.add_mesh(top, color="#7f858d", pbr=True, metallic=0.75, roughness=0.28)
    pl.add_mesh(bot, color="#7f858d", pbr=True, metallic=0.75, roughness=0.28)
    ground = pv.Plane(center=(0, 0, -1.05), direction=(0, 0, 1), i_size=80, j_size=80)
    pl.add_mesh(ground, color="#3a4048", pbr=True, metallic=0.0, roughness=0.95)
    shadow = pv.Plane(center=(0.0, 0.0, 0.02), direction=(0, 0, 1), i_size=11, j_size=11)
    pl.add_mesh(shadow, texture=soft_shadow_texture(), lighting=False)
    pl.camera.position = (26, -31, 22)
    pl.camera.focal_point = (0, 0, 4.0)
    pl.camera.up = (0, 0, 1)
    pl.camera.zoom(1.1)
    pl.add_light(pv.Light(position=(0, -40, 30), intensity=1.6, color=(1.0, 0.96, 0.88)))
    pl.add_light(pv.Light(position=(-25, -10, 20), intensity=0.6, color=(0.85, 0.9, 1.0)))
    pl.enable_anti_aliasing("msaa")


def render(a, i, pct, xs, pks, ztop, elems, norm, tris, faces, out, clim):
    pts = xs[i] * 1000.0
    zt = float(ztop[i]) * 1000.0
    s = vertex_scalar(xs[i], pks[i], elems, norm)
    mesh = make_mesh(pts, faces, s, "S33", point_rgb(pts, a.tofu))
    phys = make_mesh(pts, faces, s, "S33", point_rgb(pts, a.tofu))

    pl = pv.Plotter(off_screen=True, window_size=(900, 900))
    pl.set_background("#15191f")
    pl.add_mesh(phys, scalars="RGB", rgb=True, pbr=True, metallic=0.0, roughness=0.55, smooth_shading=True)
    add_set(pl, zt)
    pl.add_text(f"{a.tofu}  |  PhysTwin-style PBR", position="upper_left",
                color="#f7ead0", font_size=12)
    pl.screenshot(out / f"physical_{i:03d}.png")
    pl.close()

    pl = pv.Plotter(off_screen=True, window_size=(900, 900))
    pl.set_background("#15191f")
    pl.add_mesh(mesh, scalars="S33", cmap="turbo", clim=clim, pbr=True, metallic=0.0,
                roughness=0.5, smooth_shading=True, show_scalar_bar=True,
                scalar_bar_args={"title": "S33 (kPa)", "vertical": True,
                                 "position_x": 0.85, "position_y": 0.13})
    add_set(pl, zt)
    pl.add_text(f"{a.tofu}  |  iCANN-FEM S33", position="upper_left",
                color="#f7ead0", font_size=12)
    pl.screenshot(out / f"stress_{i:03d}.png")
    pl.close()

    left = Image.open(out / f"physical_{i:03d}.png").convert("RGB")
    right = Image.open(out / f"stress_{i:03d}.png").convert("RGB")
    canvas = Image.new("RGB", (left.width + right.width, left.height + 30), (12, 12, 12))
    canvas.paste(left, (0, 30)); canvas.paste(right, (left.width, 30))
    d = ImageDraw.Draw(canvas)
    d.text((8, 8), f"{a.tofu} tofu  |  {pct:.0f}% compression  |  PhysTwin-style appearance", fill=(245, 232, 210))
    d.text((left.width + 8, 8), "iCANN-FEM  |  S33 stress", fill=(245, 232, 210))
    canvas.save(out / f"combined_{i:03d}.png")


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
    all_s = np.asarray([vertex_scalar(xs[i], pks[i], elems, norm) for i in range(len(xs))])
    clim = (float(np.min(all_s)), 0.0)

    idxs = list(range(0, len(xs), a.stride))
    if idxs[-1] != len(xs) - 1:
        idxs.append(len(xs) - 1)
    for i in idxs:
        pct = 100.0 * a.strain * i / max(len(xs) - 1, 1)
        render(a, i, pct, xs, pks, ztop, elems, norm, tris, faces, out, clim)

    frames = sorted(out.glob("combined_*.png"))
    imgs = [Image.open(f).convert("RGB") for f in frames]
    imgs[0].save(out / "combined.gif", save_all=True, append_images=imgs[1:],
                 duration=max(30, int(1000 / max(a.fps, 1))), loop=0)
    before = Image.open(out / "combined_000.png").convert("RGB")
    after = imgs[-1]
    c = Image.new("RGB", (before.width, before.height * 2), (12, 12, 12))
    c.paste(before, (0, 0)); c.paste(after, (0, before.height))
    c.save(out / "comparison.png")


if __name__ == "__main__":
    raise SystemExit(main())
