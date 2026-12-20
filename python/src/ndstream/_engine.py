"""Optional Rust engine for ndstream.

When the engine is loaded, every stretch of a pipeline made of operations the
engine knows (float64 arithmetic, reductions, windows, take/skip, cumsum) is
handed to the `ndstream` Rust library, which fuses elementwise chains into one
pass and runs large chunks on several threads. Steps the engine does not know
keep running on the array backend and exchange chunks with the engine, so
results do not depend on whether the engine is present.

The library is found through `use_engine(path)` or the `NDSTREAM_ENGINE`
environment variable. Build it with `cargo build --release` in the repository's rust/ folder.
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

__all__ = ["use_engine", "engine_info", "enabled", "Session", "EngineFallbackWarning"]


class EngineFallbackWarning(UserWarning):
    """Part of a pipeline ran on the array backend although the engine is on."""



_SOURCE_FN = CFUNCTYPE(c_int, c_void_p, POINTER(POINTER(c_double)), POINTER(c_size_t))

_lib: Any = None
_path: str | None = None
#: Number of engine sessions started; lets tests confirm the engine was used.
stats = {"runs": 0}
#: A stretch of engine operations shorter than this stays on the array backend:
#: moving chunks into and out of the engine costs more than so few steps save.
min_steps = 2
#: Whether to warn when a step falls back to the array backend.
warn_on_fallback = False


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
        "nds_run_many": ([POINTER(handle), c_size_t, POINTER(handle)], None),
        "nds_next": ([handle, POINTER(POINTER(c_double)), POINTER(c_size_t)], c_int),
        "nds_runner_free": ([handle], None),
    }
    for name, (argtypes, restype) in signatures.items():
        fn = getattr(lib, name)
        fn.argtypes = argtypes
        fn.restype = restype
    return lib


def use_engine(
    path: str | bool | None = None,
    *,
    warn: bool | None = None,
    min_steps: int | None = None,
) -> bool:
    """Turn the Rust engine on or off.

    ``use_engine(path)`` loads the shared library at ``path``.
    ``use_engine()`` loads the one named by ``NDSTREAM_ENGINE``.
    ``use_engine(False)`` goes back to the array backend.
    Returns whether the engine is now on.

    ``warn=True`` emits an ``EngineFallbackWarning`` whenever a step of a
    pipeline runs on the array backend instead. ``min_steps`` sets how many
    consecutive engine operations a stretch needs before it is moved to the
    engine (default 2).
    """
    global _lib, _path, warn_on_fallback
    if warn is not None:
        warn_on_fallback = bool(warn)
    if min_steps is not None:
        if min_steps < 1:
            raise ValueError("min_steps must be at least 1")
        globals()["min_steps"] = int(min_steps)
    if path is False:
        _lib, _path = None, None
        return False
    if path is None or path is True:
        path = os.environ.get("NDSTREAM_ENGINE")
        if not path:
            raise FileNotFoundError(
                "no engine library given: pass a path or set NDSTREAM_ENGINE to the "
                "ndstream shared library (cargo build --release in rust/)"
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
    session = Session.__new__(Session)
    session._lib, session._keep, session._errors, session._runners = lib, [], [], {}
    try:
        h = session._build(root, handles, lambda n: n._plan is not None, lambda n: iter(()))  # never pulled
        return int(lib.nds_fused_ops(h))
    finally:
        for h in handles.values():
            lib.nds_free(h)


def _require() -> Any:
    if _lib is None:
        raise RuntimeError("the engine is not loaded; call use_engine(path) first")
    return _lib


class Session:
    """One stretch of a pipeline running on the engine.

    ``outputs`` are the nodes whose chunks the rest of the pipeline needs.
    ``is_engine(node)`` says whether a node belongs to the engine; any other
    node the stretch depends on is fed in from ``host_iter(node)``, an iterator
    of NumPy chunks. Outputs are evaluated together, so whatever they share is
    computed once.
    """

    def __init__(self, outputs: list, is_engine: Any, host_iter: Any) -> None:
        self._lib = lib = _require()
        self._keep: list = []
        self._errors: list = []
        self._runners: dict[int, int] = {}
        handles: dict[int, int] = {}
        try:
            roots = [self._build(n, handles, is_engine, host_iter) for n in outputs]
            array = c_void_p * len(roots)
            runners = array()
            lib.nds_run_many(array(*roots), len(roots), runners)
            self._runners = {id(n): runners[i] for i, n in enumerate(outputs)}
        finally:
            # Runners keep what they need alive; the handles were only for building.
            for h in handles.values():
                lib.nds_free(h)
        stats["runs"] += 1

    def _source(self, node: Any, host_iter: Any) -> int:
        state: dict[str, Any] = {}
        errors = self._errors

        def produce(_ctx, data_pp, frames_p):
            try:
                # Opened on the first pull, not while the session is being
                # built: the backend step may itself read from this session.
                if "chunks" not in state:
                    state["chunks"] = host_iter(node)
                chunks = state["chunks"]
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
            except BaseException as exc:  # re-raised on the Python side
                errors.append(exc)
                return 0

        callback = _SOURCE_FN(produce)
        self._keep.append((callback, state))
        cell = (c_size_t * len(node.cell_shape))(*node.cell_shape)
        length = node.length if node.bounded else -1
        return self._lib.nds_source(cell, len(node.cell_shape), length, callback, None)

    def _build(self, node: Any, handles: dict, is_engine: Any, host_iter: Any) -> int:
        if id(node) in handles:
            return handles[id(node)]
        lib = self._lib

        def parent(n: Any) -> int:
            return self._build(n, handles, is_engine, host_iter)

        if not is_engine(node):
            h = self._source(node, host_iter)
        else:
            kind, *args = node._plan
            if kind == "unary":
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

    def iterator(self, node: Any) -> Iterator[np.ndarray]:
        """Chunks of one of this session's outputs."""
        lib = self._lib
        key = id(node)
        cell = node.cell_shape
        per_frame = math.prod(cell)

        def chunks():
            try:
                data = POINTER(c_double)()
                frames = c_size_t()
                while True:
                    status = lib.nds_next(self._runners[key], byref(data), byref(frames))
                    if self._errors:
                        raise self._errors[0]
                    if status == 0:
                        return
                    if status < 0:
                        raise RuntimeError(f"engine: {lib.nds_last_error().decode()}")
                    k = frames.value
                    flat = np.ctypeslib.as_array(data, shape=(k * per_frame,))
                    yield flat.reshape((k, *cell)).copy()
            finally:
                self._release(key)

        return chunks()

    def _release(self, key: int) -> None:
        runner = self._runners.pop(key, None)
        if runner:
            self._lib.nds_runner_free(runner)

    def __del__(self) -> None:
        for key in list(getattr(self, "_runners", {})):
            self._release(key)


def _autoload() -> None:
    path = os.environ.get("NDSTREAM_ENGINE")
    if not path:
        return
    try:
        use_engine(path)
    except OSError as exc:
        warnings.warn(f"NDSTREAM_ENGINE is set but the engine could not be loaded: {exc}")


_autoload()
