# -*- coding: utf-8 -*-
"""PhysTwin-lite 豆腐控制点拖拽渲染。"""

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
    z = np.load(ROOT / "artifacts/p2/phys/control_xpbd.npz")
    frames = z["frames"]; x = z["x"]; rest = z["rest"]; ctrl = z["ctrl"]
    # tet mesh in npz? use coarse mesh
    import meshio
    m = meshio.read(ROOT / "assets/mujoco/tofu_block_coarse.msh")
    tets = np.asarray([c.data for c in m.cells if c.type == "tetra"][0], dtype=int)
    tri = boundary_faces(tets)
    faces = np.hstack([np.full((len(tri), 1), 3), tri]).ravel()
    surf = pv.PolyData(x.astype(float), faces)
    lift = 0.035
    u = x - (rest + np.array([0.0, 0.0, lift]))
    surf["stretch"] = (u[:, 2] * 1000.0)

    pl = pv.Plotter(off_screen=True, window_size=(1600, 1100))
    pl.set_background("#f3f0ea")
    pl.enable_ssao(radius=0.06, bias=0.006, kernel_size=64)
    pl.add_mesh(surf, scalars="stretch", cmap="coolwarm", clim=(0, 0.35), smooth_shading=True,
                pbr=True, roughness=0.6, metallic=0.0, specular=0.3,
                scalar_bar_args={"title": "local |u| (mm)", "vertical": True, "position_x": 0.86,
                                 "position_y": 0.25, "width": 0.06, "height": 0.5,
                                 "title_font_size": 17, "label_font_size": 14})
    table = pv.Cube(center=(0, 0, -0.004), x_length=0.050, y_length=0.038, z_length=0.008)
    pl.add_mesh(table, color="#d8c7a8", pbr=True, roughness=0.85)
    # control pads: 两侧 3x3 控制点区域
    for sx in (-1, 1):
        pts = []
        for zc in (0.004, 0.010, 0.016):
            for y in (-0.006, 0.0, 0.006):
                pts.append([sx * 0.014, y, zc + 0.035])
        pad = pv.Cube(center=(sx * 0.0155, 0.0, 0.045), x_length=0.003, y_length=0.016, z_length=0.020)
        pl.add_mesh(pad, color="#e0a63b", pbr=True, roughness=0.55)
        # 连接线（弹簧）
        for p in pts:
            line = pv.Line(np.array([sx * 0.014, 0.0, p[2]]), np.array([sx * 0.010, 0.0, p[2] - 0.004]))
            pl.add_mesh(line, color="#b07a24", line_width=2)
    pl.camera_position = [(0.10, -0.13, 0.10), (0.0, 0.0, 0.030), (0.0, 0.0, 1.0)]
    pl.camera.zoom(1.35)
    pl.add_text("P2  |  PhysTwin-lite tofu  |  control-point pull  |  lift 35 mm",
                position="upper_left", font_size=13, color="#25313a")
    pl.show(screenshot=str(ROOT / "artifacts/p2/phys/phystwin_tofu.png"), auto_close=True)
    # 前后对比
    for name, idx in (("before", 0), ("after", len(frames) - 1)):
        s = pv.PolyData(frames[idx].astype(float), faces)
        s["uz"] = (frames[idx][:, 2] - rest[:, 2]) * 1000.0
        p = pv.Plotter(off_screen=True, window_size=(1100, 900))
        p.set_background("#f3f0ea")
        p.add_mesh(s, scalars="uz", cmap="coolwarm", clim=(-2, 2), smooth_shading=True, pbr=True, roughness=0.6)
        p.add_mesh(pv.Cube(center=(0, 0, -0.004), x_length=0.048, y_length=0.036, z_length=0.008),
                   color="#d8c7a8", pbr=True, roughness=0.85)
        p.camera_position = [(0.08, -0.10, 0.08), (0, 0, 0.025), (0, 0, 1)]
        p.show(screenshot=str(ROOT / f"artifacts/p2/phys/{name}.png"), auto_close=True)
    print("saved")


if __name__ == "__main__":
    main()
