"""Optional Rust engine for ndstream.

When the engine is loaded, a pipeline made only of operations the engine knows
(float64 arithmetic, reductions, windows, take/skip, cumsum) is handed to the
`ndstream` Rust library, which fuses elementwise chains into one pass and runs
large chunks on several threads. Anything else keeps running on the array
backend, so results do not depend on whether the engine is present.

The library is found through `use_engine(path)` or the `NDSTREAM_ENGINE`
environment variable. Build it with `cargo build --release` in ndstream-rs.
"""

from __future__ import annotations

import ctypes
import math
import os
import warnings
from ctypes import (
    CFUNCTYPE,
    POINTER,
    byref,
    c_char_p,
    c_double,
    c_int,
    c_int64,
    c_size_t,
    c_uint32,
    c_void_p,
)
from typing import Any, Iterator

import numpy as np

__all__ = ["use_engine", "engine_info", "enabled", "run"]

_SOURCE_FN = CFUNCTYPE(c_int, c_void_p, POINTER(POINTER(c_double)), POINTER(c_size_t))

_lib: Any = None
_path: str | None = None
#: Number of pipelines the engine has run; lets tests confirm it was used.
stats = {"runs": 0}


def _load(path: str) -> Any:
    lib = ctypes.CDLL(path)
    handle = c_void_p
    signatures = {
        "nds_last_error": ([], c_char_p),
        "nds_threads": ([], c_size_t),
        "nds_source": ([POINTER(c_size_t), c_size_t, c_int64, _SOURCE_FN, c_void_p], handle),
        "nds_free": ([handle], None),
        "nds_fused_ops": ([handle], c_size_t),
        "nds_unary": ([handle, c_uint32], handle),
        "nds_binary": ([handle, handle, c_uint32], handle),
        "nds_binary_scalar": ([handle, c_double, c_uint32, c_int], handle),
        "nds_reduce": ([handle, c_size_t, c_uint32], handle),
        "nds_index": ([handle, c_size_t, c_size_t], handle),
        "nds_window": ([handle, c_size_t, c_size_t], handle),
        "nds_take": ([handle, c_size_t], handle),
        "nds_skip": ([handle, c_size_t], handle),
        "nds_cumsum": ([handle], handle),
        "nds_run": ([handle], handle),
        "nds_next": ([handle, POINTER(POINTER(c_double)), POINTER(c_size_t)], c_int),
        "nds_runner_free": ([handle], None),
    }
    for name, (argtypes, restype) in signatures.items():
        fn = getattr(lib, name)
        fn.argtypes = argtypes
        fn.restype = restype
    return lib


def use_engine(path: str | bool | None = None) -> bool:
    """Turn the Rust engine on or off.

    ``use_engine(path)`` loads the shared library at ``path``.
    ``use_engine()`` loads the one named by ``NDSTREAM_ENGINE``.
    ``use_engine(False)`` goes back to the array backend.
    Returns whether the engine is now on.
    """
    global _lib, _path
    if path is False:
        _lib, _path = None, None
        return False
    if path is None or path is True:
        path = os.environ.get("NDSTREAM_ENGINE")
        if not path:
            raise FileNotFoundError(
                "no engine library given: pass a path or set NDSTREAM_ENGINE to the "
                "ndstream shared library (cargo build --release in ndstream-rs)"
            )
    if not os.path.exists(path):
        raise FileNotFoundError(f"engine library not found: {path}")
    _lib, _path = _load(str(path)), str(path)
    return True


def enabled() -> bool:
    return _lib is not None


def engine_info() -> dict | None:
    """Where the engine was loaded from and how many threads it uses."""
    if _lib is None:
        return None
    return {"path": _path, "threads": int(_lib.nds_threads())}


def fused_ops(root: Any) -> int:
    """Number of elementwise steps the engine fused into ``root``'s kernel."""
    lib = _require()
    handles: dict[int, int] = {}
    try:
        return int(lib.nds_fused_ops(_build(lib, root, handles, [], [])))
    finally:
        for h in handles.values():
            lib.nds_free(h)


def _require() -> Any:
    if _lib is None:
        raise RuntimeError("the engine is not loaded; call use_engine(path) first")
    return _lib


def _source(lib: Any, node: Any, keep: list, errors: list) -> int:
    chunks = node._make([])
    state: dict[str, Any] = {}

    def produce(_ctx, data_pp, frames_p):
        try:
            while True:
                chunk = next(chunks)
                if chunk.shape[0]:
                    break
            arr = np.ascontiguousarray(chunk, dtype=np.float64)
            state["current"] = arr  # keep alive until the engine has copied it
            data_pp[0] = arr.ctypes.data_as(POINTER(c_double))
            frames_p[0] = arr.shape[0]
            return 1
        except StopIteration:
            return 0
        except BaseException as exc:  # re-raised by run() on the Python side
            errors.append(exc)
            return 0

    callback = _SOURCE_FN(produce)
    keep.append((callback, state))
    cell = (c_size_t * len(node.cell_shape))(*node.cell_shape)
    length = node.length if node.bounded else -1
    return lib.nds_source(cell, len(node.cell_shape), length, callback, None)


def _build(lib: Any, node: Any, handles: dict, keep: list, errors: list) -> int:
    if id(node) in handles:
        return handles[id(node)]

    def parent(n: Any) -> int:
        return _build(lib, n, handles, keep, errors)

    kind, *args = node._plan
    if kind == "source":
        h = _source(lib, node, keep, errors)
    elif kind == "unary":
        code, a = args
        h = lib.nds_unary(parent(a), code)
    elif kind == "binary":
        code, a, b = args
        h = lib.nds_binary(parent(a), parent(b), code)
    elif kind == "scalar":
        code, a, value, scalar_left = args
        h = lib.nds_binary_scalar(parent(a), value, code, scalar_left)
    elif kind == "reduce":
        code, a, axis = args
        h = lib.nds_reduce(parent(a), axis, code)
    elif kind == "index":
        a, axis, i = args
        h = lib.nds_index(parent(a), axis, i)
    elif kind == "window":
        a, size, step = args
        h = lib.nds_window(parent(a), size, step)
    elif kind == "take":
        a, n = args
        h = lib.nds_take(parent(a), n)
    elif kind == "skip":
        a, n = args
        h = lib.nds_skip(parent(a), n)
    elif kind == "cumsum":
        (a,) = args
        h = lib.nds_cumsum(parent(a))
    else:  # pragma: no cover
        raise RuntimeError(f"unknown engine plan {kind!r}")
    if not h:
        raise RuntimeError(f"engine: {lib.nds_last_error().decode()}")
    handles[id(node)] = h
    return h


def run(root: Any) -> Iterator[np.ndarray]:
    """Evaluate ``root`` on the engine, yielding NumPy chunks."""
    lib = _require()
    handles: dict[int, int] = {}
    keep: list = []
    errors: list = []
    runner = None
    cell = root.cell_shape
    per_frame = math.prod(cell)
    stats["runs"] += 1
    try:
        runner = lib.nds_run(_build(lib, root, handles, keep, errors))
        data = POINTER(c_double)()
        frames = c_size_t()
        while True:
            status = lib.nds_next(runner, byref(data), byref(frames))
            if errors:
                raise errors[0]
            if status == 0:
                return
            if status < 0:
                raise RuntimeError(f"engine: {lib.nds_last_error().decode()}")
            k = frames.value
            flat = np.ctypeslib.as_array(data, shape=(k * per_frame,))
            yield flat.reshape((k, *cell)).copy()
    finally:
        if runner:
            lib.nds_runner_free(runner)
        for h in handles.values():
            lib.nds_free(h)


def _autoload() -> None:
    path = os.environ.get("NDSTREAM_ENGINE")
    if not path:
        return
    try:
        use_engine(path)
    except OSError as exc:
        warnings.warn(f"NDSTREAM_ENGINE is set but the engine could not be loaded: {exc}")


_autoload()
