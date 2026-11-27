# -*- coding: utf-8 -*-
"""从 Zenodo 的 JAX pickle 中恢复权重，不安装 JAX。

背景：权重是 `jax._src.array._reconstruct_array` 的 pickled 形式。
我们在 `pickle.Unpickler.find_class` 里把它替换成一个只依赖 numpy 的
重建函数，从而在 Windows / 无 JAX 环境下也能读出数值。

安全提示：pickle 可能执行任意代码，只允许加载本仓库信任的 Zenodo 数据。
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np


def _reconstruct_array(reconstructor, args, state, kwds=None):
    """还原 JAX 数组的 payload。

    JAX 的 reduce 结构（pickle 协议 4）：
        (reconstructor, args, state, kwds)
        state = (1, shape, dtype, weak_type, buffer)
    其中 buffer 是原始字节，足够重建 ndarray；不需要 jaxlib。
    """
    if not isinstance(state, tuple) or len(state) < 5:
        raise ValueError(f"未知的 JAX 数组 state: {state!r}")
    shape = tuple(state[1])
    dtype = np.dtype(state[2])
    buffer = state[4]
    if buffer is None:
        return np.zeros(shape, dtype=dtype)
    return np.frombuffer(buffer, dtype=dtype).reshape(shape).copy()


class _JaxUnpickler(pickle.Unpickler):
    """把 jax.* 的符号替换为 numpy 实现；其他模块正常导入。"""

    def find_class(self, module: str, name: str) -> Any:
        if module.startswith("jax"):
            if name == "_reconstruct_array":
                return _reconstruct_array
            # 非数组的 JAX 对象（如 ShapeDtypeStruct）在 P0 不需要
            def _unsupported(*a, **k):
                return None

            return _unsupported
        return super().find_class(module, name)


def load_jax_pickle(path: str | Path) -> dict:
    """加载单个权重 pkl；返回嵌套 dict。"""
    path = Path(path)
    with path.open("rb") as f:
        obj = _JaxUnpickler(f).load()
    if not isinstance(obj, dict):
        raise TypeError(f"权重文件顶层不是 dict: {path}")
    return obj


def flatten_weights(obj: Any, prefix: str = "") -> dict[str, np.ndarray]:
    """把嵌套 dict 展平成 `a.b.c -> ndarray`，跳过 None。"""
    out: dict[str, np.ndarray] = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            out.update(flatten_weights(v, key))
    elif isinstance(obj, np.ndarray):
        out[prefix] = obj
    elif obj is not None:
        # 标量（少数 pkl 可能存 python float）统一转 0-d ndarray
        out[prefix] = np.asarray(obj)
    return out


def summarize_weights(arrays: dict[str, np.ndarray]) -> dict:
    """只把标量写进 JSON，数组只记录 shape，避免摘要文件过大。"""
    scalars: dict[str, float] = {}
    shapes: dict[str, list[int]] = {}
    for k, v in sorted(arrays.items()):
        arr = np.asarray(v)
        if arr.size == 1:
            scalars[k] = float(arr.reshape(-1)[0])
        else:
            shapes[k] = list(arr.shape)
    return {"n_arrays": len(arrays), "scalars": scalars, "shapes": shapes}


def save_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    """保存为 npz；键里的点替换成双下划线，方便跨工具读取。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{k.replace(".", "__"): v for k, v in arrays.items()})
