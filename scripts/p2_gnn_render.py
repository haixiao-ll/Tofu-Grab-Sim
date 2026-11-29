# -*- coding: utf-8 -*-
"""P2 GNN 抓取最终渲染：Fin Ray 指、豆腐挤压、桌面。"""

from pathlib import Path

import numpy as np
import pyvista as pv

ROOT = Path(__file__).resolve().parents[1]


def boundary_faces(tets):
    faces = {}
    for t in tets:
        for a, b, c in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)):
            tri = tuple(sorted((int(t[a]), int(t[b]), int(t[c]))))
            faces[tri] = faces.get(tri, 0) + 1
    return np.asarray([k for k, v in faces.items() if v == 1], dtype=np.int64)


def finger(side):
    prof = np.array([
        (-0.0245, 0.052), (-0.0225, 0.034), (-0.0205, 0.014), (-0.0175, 0.002),
        (-0.0145, 0.002), (-0.0155, 0.022), (-0.0175, 0.040), (-0.0195, 0.052),
    ])
    prof[:, 0] *= side
    pts = np.column_stack([prof[:, 0], np.full(len(prof), -0.010), prof[:, 1]])
    poly = pv.PolyData(pts)
    poly.faces = np.hstack([[len(pts)], np.arange(len(pts))]).astype(np.int64)
    body = poly.extrude((0.0, 0.020, 0.0), capping=True)
    ribs = []
    for zc in (0.012, 0.028, 0.044):
        xo = -0.0205 if side > 0 else 0.0205
        ribs.append(pv.Cube(center=(xo, 0.0, zc), x_length=0.0015,
                            y_length=0.021, z_length=0.0022))
    return body, ribs


def main():
    z = np.load(ROOT / "artifacts/p2/gnn/grasp.npz")
    x = z["x"]; rest = z["rest"]; tets = z["tets"]
    tri = boundary_faces(tets)
    faces = np.hstack([np.full((len(tri), 1), 3), tri]).astype(np.int64)
    surf = pv.PolyData(x.astype(np.float64), faces.ravel())
    u = x - (rest + np.array([0.0, 0.0, 0.012]))
    surf["squeeze"] = np.abs(u[:, 0]) * 1000.0

    pl = pv.Plotter(off_screen=True, window_size=(1600, 1100))
    pl.set_background("#f3f0ea")
    pl.enable_ssao(radius=0.05, bias=0.005, kernel_size=64)
    pl.add_mesh(surf, scalars="squeeze", cmap="OrRd", clim=(0.0, 4.5), smooth_shading=True,
                pbr=True, metallic=0.0, roughness=0.62, specular=0.25,
                scalar_bar_args={"title": "squeeze |ux| (mm)", "vertical": True,
                                 "position_x": 0.86, "position_y": 0.25, "width": 0.06, "height": 0.5,
                                 "title_font_size": 17, "label_font_size": 14})
    table = pv.Cube(center=(0, 0, -0.004), x_length=0.048, y_length=0.036, z_length=0.008)
    pl.add_mesh(table, color="#d8c7a8", pbr=True, roughness=0.85, metallic=0.0)
    for side in (-1, 1):
        body, ribs = finger(side)
        pl.add_mesh(body, color="#2e5d8a" if side < 0 else "#274f78", pbr=True,
                    metallic=0.2, roughness=0.42)
        for b in ribs:
            pl.add_mesh(b, color="#1e3d5c", pbr=True, metallic=0.25, roughness=0.4)
        pad = pv.Cube(center=(side * 0.0152, 0.0, 0.012), x_length=0.0014,
                      y_length=0.017, z_length=0.020)
        pl.add_mesh(pad, color="#e0a63b", pbr=True, roughness=0.55)
    pl.camera_position = [(0.105, -0.135, 0.095), (0.0, 0.0, 0.020), (0.0, 0.0, 1.0)]
    pl.camera.zoom(1.15)
    pl.add_light(pv.Light(position=(0.05, -0.06, 0.12), intensity=1.2, light_type="scene light"))
    pl.add_text("P2  |  iCANN-constrained GNN  |  firm tofu  |  lift 12 mm", position="upper_left", font_size=13, color="#25313a")
    pl.show(screenshot=str(ROOT / "artifacts/p2/gnn/p2_gnn_final.png"), auto_close=True)
    print("saved")


if __name__ == "__main__":
    main()
