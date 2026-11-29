# -*- coding: utf-8 -*-
"""P2 GNN 双物体（豆腐块/圆柱）最终渲染。"""

from pathlib import Path

import numpy as np
import pyvista as pv
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]


def boundary_faces(tets):
    d = {}
    for t in tets:
        for a, b, c in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)):
            k = tuple(sorted((int(t[a]), int(t[b]), int(t[c]))))
            d[k] = d.get(k, 0) + 1
    return np.asarray([k for k, v in d.items() if v == 1], dtype=np.int64)


def finger(side, pad_x, lift=0.0):
    prof = np.array([
        (-0.0245, 0.052), (-0.0225, 0.034), (-0.0205, 0.014), (-0.0175, 0.002),
        (-0.0145, 0.002), (-0.0155, 0.022), (-0.0175, 0.040), (-0.0195, 0.052),
    ])
    prof[:, 0] *= -side
    pts = np.column_stack([prof[:, 0], np.full(len(prof), -0.010), prof[:, 1] + lift])
    poly = pv.PolyData(pts)
    poly.faces = np.hstack([[len(pts)], np.arange(len(pts))]).astype(np.int64)
    body = poly.extrude((0.0, 0.020, 0.0), capping=True)
    ribs = [pv.Cube(center=(0.0205 * side, 0.0, zc + lift), x_length=0.0015, y_length=0.021, z_length=0.0022)
            for zc in (0.012, 0.028, 0.044)]
    pad = pv.Cube(center=(pad_x, 0.0, 0.012 + lift), x_length=0.0014, y_length=0.017, z_length=0.020)
    return body, ribs, pad


def render(npz, lift, pad_x, title, out):
    z = np.load(npz); x = z["x"]; rest = z["rest"]; tets = z["tets"]
    tri = boundary_faces(tets)
    faces = np.hstack([np.full((len(tri), 1), 3), tri]).ravel()
    surf = pv.PolyData(x.astype(np.float64), faces)
    u = x - (rest + np.array([0.0, 0.0, lift]))
    surf["sq"] = np.abs(u[:, 0]) * 1000.0
    pl = pv.Plotter(off_screen=True, window_size=(1250, 900))
    pl.set_background("#f3f0ea"); pl.enable_ssao(radius=0.05, bias=0.005, kernel_size=64)
    pl.add_mesh(surf, scalars="sq", cmap="OrRd", clim=(0, 5.0), smooth_shading=True, pbr=True,
                metallic=0.0, roughness=0.6, specular=0.25,
                scalar_bar_args={"title": "squeeze (mm)", "vertical": True, "position_x": 0.88,
                                 "position_y": 0.3, "width": 0.05, "height": 0.4, "title_font_size": 14,
                                 "label_font_size": 12})
    table = pv.Cube(center=(0, 0, -0.004), x_length=0.048, y_length=0.036, z_length=0.008)
    pl.add_mesh(table, color="#d8c7a8", pbr=True, roughness=0.85)
    for side in (-1, 1):
        body, ribs, pad = finger(side, pad_x * side, lift)
        pl.add_mesh(body, color="#2e5d8a", pbr=True, metallic=0.2, roughness=0.42)
        for b in ribs:
            pl.add_mesh(b, color="#1e3d5c", pbr=True, metallic=0.25, roughness=0.4)
        pl.add_mesh(pad, color="#e0a63b", pbr=True, roughness=0.55)
    pl.camera_position = [(0.12, -0.16, 0.11), (0.0, 0.0, 0.035), (0.0, 0.0, 1.0)]
    pl.camera.zoom(1.0)
    pl.add_light(pv.Light(position=(0.05, -0.06, 0.12), intensity=1.2, light_type="scene light"))
    pl.add_text(title, position="upper_left", font_size=13, color="#25313a")
    pl.show(screenshot=str(out), auto_close=True)


def main():
    b = ROOT / "artifacts/p2/gnn/p2_gnn_block.png"
    c = ROOT / "artifacts/p2/gnn/p2_gnn_cyl.png"
    render(ROOT / "artifacts/p2/gnn/grasp_high.npz", 0.035, 0.0152, "block 30x30x20 mm | lift 35 mm", b)
    render(ROOT / "artifacts/p2/gnn/cyl_grasp_high.npz", 0.035, 0.0108, "cylinder r=10 mm | lift 35 mm", c)
    im1 = Image.open(b).convert("RGB"); im2 = Image.open(c).convert("RGB")
    W = im1.width + im2.width; H = max(im1.height, im2.height) + 60
    out = Image.new("RGB", (W, H), "#f3f0ea"); out.paste(im1, (0, 60)); out.paste(im2, (im1.width, 60))
    d = ImageDraw.Draw(out)
    d.text((20, 18), "P2  |  iCANN-constrained GNN  |  Fin Ray  |  lift 35 mm", fill="#25313a")
    out.save(ROOT / "artifacts/p2/gnn/p2_gnn_high.png")
    print("saved both")


if __name__ == "__main__":
    main()
