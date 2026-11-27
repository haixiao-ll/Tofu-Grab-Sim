# -*- coding: utf-8 -*-
"""Zenodo 16993236 实验曲线的发现、元数据解析与单位换算。

论文实验：8 mm 直径、10 mm 高的圆柱试样，侧向约束压缩。
原始列：Time (s), Encoder (rad), Torque (Nm), Marker, Normal force (N), Gap (um)。

本模块只负责“读对、单位对、坐标对”，不做平滑/插值/拟合；
这些属于 P0/P1 的数据处理与标定步骤，必须在数据卡里写清楚。
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

TOFU_TYPES: tuple[str, ...] = ("silken", "firm", "extrafirm")
SPLITS: tuple[str, ...] = ("train", "test")
RATE_BY_CONDITION: dict[str, float] = {
    "rate20": 0.2,
    "rate40": 0.4,
    "rate60": 0.6,
}


@dataclass(frozen=True)
class CurveMeta:
    """一条曲线的来源信息，全部由路径推导，避免手工维护映射表。"""

    path: Path
    tofu: str
    split: str
    condition: str
    specimen: str

    @property
    def nominal_rate_s(self) -> float | None:
        """名义加载速率 [1/s]；test 是 30%/s→50%/s 双段，返回 None。"""
        return RATE_BY_CONDITION.get(self.condition)

    @property
    def key(self) -> str:
        """稳定的短 ID，用于 CSV/JSON/图例。"""
        return f"{self.tofu}_{self.split}_{self.condition}_{self.specimen}"


@dataclass
class Curve:
    """一条已换算的曲线。

    内部单位：时间 s、gap µm、力 N、stretch 无量纲、应力 kPa。

    符号约定（D2=B）：压缩为负。论文 Eq. 数据处理给出 S = F/(Aλ)，
    论文的 F 在压缩时为负；Zenodo 原始 F 在压缩时为正，因此这里乘 -1，
    使内部与论文/图 9/图 10 的负号一致。

    """

    meta: CurveMeta
    time_s: np.ndarray
    gap_um: np.ndarray
    force_n: np.ndarray
    stretch: np.ndarray
    stress_kpa: np.ndarray
    initial_gap_um: float
    area_mm2: float
    n_raw_rows: int
    n_dropped_rows: int

    def __len__(self) -> int:
        return int(self.time_s.size)


def _read_header(path: Path) -> list[str]:
    """读取表头；去掉空列名（原始文件行尾多一个 tab）。"""
    with path.open("r", encoding="utf-8-sig") as f:
        header = f.readline().strip().split("\t")
    return [h.strip() for h in header if h.strip()]


def _read_columns(path: Path) -> tuple[list[str], np.ndarray]:
    """读取数值表，去掉全 NaN 的空列。"""
    header = _read_header(path)
    raw = np.genfromtxt(path, delimiter="\t", skip_header=1, dtype=float)
    if raw.ndim != 2:
        raise ValueError(f"数据不是二维表: {path}")
    # 原始文件最后一列是空列 -> 全 NaN；按列删除，保持 header 对齐
    keep = ~np.isnan(raw).all(axis=0)
    values = raw[:, keep]
    if values.shape[1] != len(header):
        raise ValueError(
            f"列数不一致: {path} header={len(header)} data={values.shape[1]}"
        )
    return header, values


def parse_meta(experimental_root: Path, path: Path) -> CurveMeta:
    """从路径解析 tofu/split/condition/specimen。

    约定目录：
      experimental_data/tofu_silken/train/rate40/conf-compr_silken_train_40pc_1.txt
      experimental_data/tofu_silken/test/conf-compr_silken_test_30-50pc_1.txt
    """
    rel = path.relative_to(experimental_root)
    parts = rel.parts
    if len(parts) < 3 or not parts[0].startswith("tofu_"):
        raise ValueError(f"无法解析数据路径: {rel}")
    tofu = parts[0].removeprefix("tofu_")
    split = parts[1]
    condition = parts[2] if parts[2].startswith("rate") else "test"
    specimen = path.stem
    return CurveMeta(path=path, tofu=tofu, split=split, condition=condition, specimen=specimen)


def load_paper108_manifest(path: str | Path) -> set[str]:
    """读取 paper108 清单，返回相对 experimental_data 的路径集合。

    清单由 `scripts/build_paper108_manifest.py` 从训练代码的 files_3 + test
    目录还原；只保留 paper108=1 的行。
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"paper108 清单不存在: {path}")
    keep: set[str] = set()
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if str(row.get("paper108", "0")).strip() in {"1", "true", "True"}:
                keep.add(str(row["path"]).replace("\\", "/"))
    if len(keep) != 108:
        raise ValueError(f"paper108 清单应有 108 条，实际 {len(keep)}: {path}")
    return keep


def discover_curves(
    experimental_root: Path, manifest: str | Path | None = None
) -> list[Path]:
    """递归发现所有 .txt 曲线，按路径排序保证可复现。

    manifest 非空时只保留 paper108=1 的 108 条；原始文件不动。
    """
    if not experimental_root.exists():
        raise FileNotFoundError(f"实验数据目录不存在: {experimental_root}")
    files = sorted(experimental_root.rglob("*.txt"))
    if manifest is not None:
        keep = load_paper108_manifest(manifest)
        files = [p for p in files if p.relative_to(experimental_root).as_posix() in keep]
    if not files:
        raise FileNotFoundError(f"实验数据目录下没有可用 .txt: {experimental_root}")
    return files


def load_curve(
    path: Path,
    experimental_root: Path,
    diameter_mm: float = 8.0,
    initial_gap_samples: int = 10,
) -> Curve:
    """读取单条曲线并换算 stretch / 第二 Piola 应力。

    公式（论文 §2 Data processing）：
        λ = g / g0
        S = -F / (A0 * λ)          # D2=B：内部压缩为负
    其中 A0 = π (D/2)^2 是初始截面积；F 取原始 Normal force。
    Zenodo 原始 F 在压缩时为正，乘 -1 后压缩应力为负，与论文一致。
    """
    header, values = _read_columns(path)
    idx = {name: i for i, name in enumerate(header)}
    for required in ("Time (s)", "Normal force (N)", "Gap (um)"):
        if required not in idx:
            raise KeyError(f"{path} 缺少列 {required!r}，实际表头: {header}")

    time_raw = values[:, idx["Time (s)"]]
    force_raw = values[:, idx["Normal force (N)"]]
    gap_raw = values[:, idx["Gap (um)"]]

    finite = np.isfinite(time_raw) & np.isfinite(force_raw) & np.isfinite(gap_raw)
    n_raw = int(time_raw.size)
    time_raw, force_raw, gap_raw = time_raw[finite], force_raw[finite], gap_raw[finite]

    order = np.argsort(time_raw, kind="stable")
    time_raw, force_raw, gap_raw = time_raw[order], force_raw[order], gap_raw[order]

    # 去掉重复时间戳（保留第一次出现）；只影响数值微分，不影响积分曲线
    keep = np.concatenate(([True], np.diff(time_raw) > 0))
    time_raw, force_raw, gap_raw = time_raw[keep], force_raw[keep], gap_raw[keep]

    if time_raw.size < 10:
        raise ValueError(f"有效样本太少: {path} ({time_raw.size})")

    time_s = time_raw - time_raw[0]
    n0 = min(initial_gap_samples, gap_raw.size)
    initial_gap_um = float(np.median(gap_raw[:n0]))
    if initial_gap_um <= 0:
        raise ValueError(f"初始 gap 非正: {path} ({initial_gap_um})")

    area_mm2 = float(np.pi * (diameter_mm / 2.0) ** 2)
    stretch = gap_raw / initial_gap_um
    # N / mm^2 = MPa；*1000 -> kPa
    # D2=B：论文约定压缩为负；原始 Normal force 压缩为正，所以乘 -1
    stress_kpa = -force_raw / (area_mm2 * stretch) * 1000.0

    return Curve(
        meta=parse_meta(experimental_root, path),
        time_s=time_s,
        gap_um=gap_raw,
        force_n=force_raw,
        stretch=stretch,
        stress_kpa=stress_kpa,
        initial_gap_um=initial_gap_um,
        area_mm2=area_mm2,
        n_raw_rows=n_raw,
        n_dropped_rows=n_raw - int(time_raw.size),
    )
