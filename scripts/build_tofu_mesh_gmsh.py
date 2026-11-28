# -*- coding: utf-8 -*-
"""用 gmsh 生成 MuJoCo 可读的圆柱四面体网格（GMSH 2.2 ASCII，仅 tets）。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def build_mesh(
    diameter_m: float,
    height_m: float,
    mesh_size_m: float,
    out_msh: Path,
) -> dict:
    import gmsh

    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("tofu_cyl")
    gmsh.model.occ.addCylinder(0.0, 0.0, 0.0, 0.0, 0.0, height_m, diameter_m / 2.0)
    gmsh.model.occ.synchronize()
    gmsh.option.setNumber("Mesh.MeshSizeMin", mesh_size_m * 0.7)
    gmsh.option.setNumber("Mesh.MeshSizeMax", mesh_size_m)
    gmsh.option.setNumber("Mesh.Algorithm3D", 1)  # Delaunay
    gmsh.model.mesh.generate(3)

    node_tags, coords, _ = gmsh.model.mesh.getNodes()
    coords = np.asarray(coords, dtype=float).reshape(-1, 3)
    node_tags = np.asarray(node_tags, dtype=np.int64)
    tag2new = {int(t): i + 1 for i, t in enumerate(node_tags)}

    elem_types, _, elem_nodes = gmsh.model.mesh.getElements(dim=3)
    tets = []
    for typ, nodes in zip(elem_types, elem_nodes):
        if typ != 4:  # 4-node tetrahedron only
            continue
        arr = np.asarray(nodes, dtype=np.int64).reshape(-1, 4)
        tets.append(arr)
    if not tets:
        raise RuntimeError("gmsh 没有生成四面体")
    tets = np.vstack(tets)
    tets_new = np.vectorize(tag2new.get)(tets)
    gmsh.finalize()

    out_msh.parent.mkdir(parents=True, exist_ok=True)
    with out_msh.open("w", encoding="ascii") as f:
        f.write("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n")
        f.write(f"$Nodes\n{len(coords)}\n")
        for i, (x, y, z) in enumerate(coords, start=1):
            f.write(f"{i} {x:.9g} {y:.9g} {z:.9g}\n")
        f.write("$EndNodes\n")
        f.write(f"$Elements\n{len(tets_new)}\n")
        for i, tet in enumerate(tets_new, start=1):
            f.write(f"{i} 4 0 " + " ".join(str(int(x)) for x in tet) + "\n")
        f.write("$EndElements\n")

    # 体积与质量
    vol = 0.0
    for tet in tets_new - 1:
        p = coords[tet]
        vol += abs(np.linalg.det(np.stack([p[1] - p[0], p[2] - p[0], p[3] - p[0]], axis=1))) / 6.0
    meta = {
        "n_nodes": int(len(coords)),
        "n_tets": int(len(tets_new)),
        "volume_mm3": float(vol * 1e9),
        "diameter_m": diameter_m,
        "height_m": height_m,
        "mesh_size_m": mesh_size_m,
        "msh": str(out_msh).replace("\\", "/"),
    }
    return meta


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--diameter", type=float, default=0.008)
    p.add_argument("--height", type=float, default=0.010)
    p.add_argument("--size", type=float, default=0.0012)
    p.add_argument("--out", default="assets/mujoco/tofu_cyl.msh")
    p.add_argument("--meta", default="assets/mujoco/tofu_cyl_mesh.json")
    args = p.parse_args()
    meta = build_mesh(args.diameter, args.height, args.size, Path(args.out))
    Path(args.meta).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(meta)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
