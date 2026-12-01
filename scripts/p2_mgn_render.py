# -*- coding: utf-8 -*-
"""P2 MeshGraphNet 豆腐拖拽最终渲染。"""

from pathlib import Path

import numpy as np
import pyvista as pv

ROOT = Path(__file__).resolve().parents[1]


def boundary_faces(tets):
    d = {}
    for t in tets:
        for a, b, c in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)):
            k = tuple(sorted((int(t[a]), int(t[b]), int(t[c]))))
            d[k] = d.get(k, 0) + 1
    return np.asarray([k for k, v in d.items() if v == 1], dtype=np.int64)


def main():
    z = np.load(ROOT / "artifacts/p2/phys/xpbd_gnn_auto.npz")
    frames = z["frames"]; rest = z["rest"]; tets = z["tets"]
    x = frames[-1]
    tri = boundary_faces(tets)
    faces = np.hstack([np.full((len(tri), 1), 3), tri]).ravel()
    surf = pv.PolyData(x.astype(float), faces)
    lift = 0.035
    u = x - (rest + np.array([0.0, 0.0, lift]))
    surf["local"] = np.linalg.norm(u, axis=1) * 1000.0

    pl = pv.Plotter(off_screen=True, window_size=(1600, 1100))
    pl.set_background("#f3f0ea")
    pl.enable_ssao(radius=0.06, bias=0.006, kernel_size=64)
    pl.add_mesh(surf, scalars="local", cmap="coolwarm", clim=(0, 6), smooth_shading=True,
                pbr=True, roughness=0.6, metallic=0.0, specular=0.3,
                scalar_bar_args={"title": "local |u| (mm)", "vertical": True, "position_x": 0.87,
                                 "position_y": 0.25, "width": 0.055, "height": 0.5,
                                 "title_font_size": 16, "label_font_size": 13})
    table = pv.Cube(center=(0, 0, -0.004), x_length=0.050, y_length=0.038, z_length=0.008)
    pl.add_mesh(table, color="#d8c7a8", pbr=True, roughness=0.85)
    # 两侧控制点/拖拽板
    for sx in (-1, 1):
        pad = pv.Cube(center=(sx * 0.016, 0.0, 0.030), x_length=0.004, y_length=0.016, z_length=0.030)
        pl.add_mesh(pad, color="#e0a63b", pbr=True, roughness=0.55)
        for zc in (0.018, 0.030, 0.042):
            for y in (-0.005, 0.0, 0.005):
                pl.add_mesh(pv.Sphere(radius=0.0012, center=(sx * 0.014, y, zc)),
                            color="#b07a24", pbr=True, roughness=0.5)
    pl.camera_position = [(0.09, -0.12, 0.09), (0.0, 0.0, 0.030), (0.0, 0.0, 1.0)]
    pl.camera.zoom(1.25)
    pl.add_text("P2  |  XPBD+iCANN+GNN autonomous  |  control-point drag  |  iCANN physics feature",
                position="upper_left", font_size=12, color="#25313a")
    pl.show(screenshot=str(ROOT / "artifacts/p2/phys/mgn_final.png"), auto_close=True)
    print("saved")


if __name__ == "__main__":
    main()
