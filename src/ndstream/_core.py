"""Core of ndstream: N-dimensional arrays whose first axis may never end.

Model
-----
An ``NdStream`` has a shape like ``(T, 4, 3)``. Axis 0 is the *stream axis*:
it is either a known length (stored history) or ``UNBOUNDED`` (a live feed).
The remaining axes are the *cell shape* of one frame.

Data moves through the graph in chunks of shape ``(k, *cell_shape)``. A stored
array is one big chunk; a live feed is many small ones. Every operation is
written against chunks, so the same code path serves both.

Shapes are checked when an expression is *built*, before any data is pulled.

Backends
--------
Chunks can be NumPy arrays or arrays of any library that follows the Python
array API standard (JAX, CuPy, ...). Operations go through the array's own
namespace, so data stays in the library, and on the device, it came from.

A float64 NumPy pipeline built only from operations the Rust engine knows also
carries a *plan*; when the engine is loaded such a pipeline runs there instead
(see ``_engine``).
"""

from __future__ import annotations

import itertools
import math
import operator
from typing import Any, Callable, Iterable, Iterator, Sequence, Union

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from . import _engine

__all__ = [
    "UNBOUNDED",
    "NdStream",
    "ShapeError",
    "UnboundedError",
    "array",
    "stream",
    "spec",
    "apply",
    "lift",
]


class _Unbounded:
    """The length of a stream axis that never ends."""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self) -> str:
        return "∞"


UNBOUNDED = _Unbounded()
Length = Union[int, _Unbounded]


class ShapeError(ValueError):
    """Shapes do not agree. Raised while building an expression."""


class UnboundedError(RuntimeError):
    """The operation needs the whole stream axis, and it never ends."""


def _fmt(shape: Sequence[Any]) -> str:
    inner = ", ".join(str(d) for d in shape)
    return f"({inner},)" if len(shape) == 1 else f"({inner})"


def _namespace(x: Any) -> Any:
    """The array-API namespace an array belongs to; NumPy for anything else."""
    get = getattr(x, "__array_namespace__", None)
    return get() if get is not None else np


def _rows(a: Any, index: Any) -> Any:
    """Index the stream axis only. The array API wants every axis accounted for."""
    return a[index, ...]


def _is_float64(xp: Any, dtype: Any) -> bool:
    return xp is np and dtype == np.float64


def _dtype(xp: Any, dtype: Any) -> Any:
    if xp is np:
        return np.dtype(dtype)
    return {float: xp.float64, int: xp.int64, bool: xp.bool}.get(dtype, dtype)


# Operation codes shared with the Rust engine (see ndstream-rs/src/ffi.rs).
_UNARY = {"neg": 0, "abs": 1, "sqrt": 2, "exp": 3, "log": 4}
_BINARY = {"add": 0, "sub": 1, "mul": 2, "truediv": 3, "pow": 4, "minimum": 5, "maximum": 6}
_REDUCE = {"sum": 0, "mean": 1, "std": 2, "var": 3, "min": 4, "max": 5}


class NdStream:
    """An N-dimensional array whose first axis is a bounded or unbounded stream."""

    __slots__ = ("length", "cell_shape", "dtype", "xp", "_parents", "_make", "_label", "_plan")
    __array_ufunc__ = None  # make `ndarray <op> NdStream` defer to NdStream
    __hash__ = object.__hash__

    def __init__(
        self,
        length: Length,
        cell_shape: Sequence[int],
        dtype: Any,
        parents: Sequence["NdStream"],
        make: Callable[[list[Iterator[Any]]], Iterator[Any]],
        label: str,
        xp: Any = None,
        plan: tuple | None = None,
    ) -> None:
        self.length = length
        self.cell_shape = tuple(int(d) for d in cell_shape)
        self.dtype = dtype
        self._parents = tuple(parents)
        self._make = make
        self._label = label
        self.xp = xp if xp is not None else (parents[0].xp if parents else np)
        self._plan = plan

    # ------------------------------------------------------------------ shape

    @property
    def shape(self) -> tuple:
        return (self.length, *self.cell_shape)

    @property
    def rank(self) -> int:
        return 1 + len(self.cell_shape)

    @property
    def bounded(self) -> bool:
        return self.length is not UNBOUNDED

    def __repr__(self) -> str:
        return f"NdStream(shape={_fmt(self.shape)}, dtype={self.dtype})"

    def __len__(self) -> int:
        if not self.bounded:
            raise TypeError("an unbounded NdStream has no len()")
        return self.length  # type: ignore[return-value]

    def __bool__(self) -> bool:
        raise TypeError("the truth value of an NdStream is ambiguous")

    def _derive(self, length, cell_shape, dtype, make, label, plan=None) -> "NdStream":
        """A node computed from this one alone."""
        if plan is not None and not (self._plan is not None and _is_float64(self.xp, dtype)):
            plan = None
        return NdStream(length, cell_shape, dtype, [self], make, label, self.xp, plan)

    def _ones(self, *lead: int) -> Any:
        return self.xp.ones((*lead, *self.cell_shape), dtype=self.dtype)

    # ------------------------------------------------------------- evaluation

    def chunks(self) -> Iterator[Any]:
        """Iterate over chunks of shape ``(k, *cell_shape)`` as data arrives."""
        return _run(self)

    def __iter__(self) -> Iterator[Any]:
        """Iterate over frames, each of shape ``cell_shape``."""
        for chunk in _run(self):
            for i in range(chunk.shape[0]):
                yield _rows(chunk, i)

    def collect(self) -> Any:
        """Collect a bounded stream into one array of its own backend."""
        if not self.bounded:
            raise UnboundedError(
                f"cannot collect a stream of shape {_fmt(self.shape)}; "
                "bound it first with .take(n)"
            )
        parts = list(_run(self))
        if not parts:
            return self.xp.zeros((0, *self.cell_shape), dtype=self.dtype)
        return parts[0] if len(parts) == 1 else _namespace(parts[0]).concat(parts, axis=0)

    def to_numpy(self) -> np.ndarray:
        """Collect a bounded stream into one NumPy array."""
        return np.asarray(self.collect())

    # --------------------------------------------------------- stream-axis ops

    def take(self, n: int) -> "NdStream":
        """The first ``n`` frames. Never pulls more than ``n`` from upstream."""
        if n < 0:
            raise ValueError("take(n) needs n >= 0")
        length = n if not self.bounded else min(n, self.length)

        def make(its):
            remaining = n
            if remaining == 0:
                return
            for chunk in its[0]:
                if chunk.shape[0] >= remaining:
                    yield _rows(chunk, slice(None, remaining))
                    return
                yield chunk
                remaining -= chunk.shape[0]

        return self._derive(length, self.cell_shape, self.dtype, make, "take", ("take", self, n))

    def skip(self, n: int) -> "NdStream":
        """Everything after the first ``n`` frames."""
        if n < 0:
            raise ValueError("skip(n) needs n >= 0")
        length = UNBOUNDED if not self.bounded else max(0, self.length - n)

        def make(its):
            remaining = n
            for chunk in its[0]:
                if remaining >= chunk.shape[0]:
                    remaining -= chunk.shape[0]
                    continue
                yield _rows(chunk, slice(remaining, None))
                remaining = 0

        return self._derive(length, self.cell_shape, self.dtype, make, "skip", ("skip", self, n))

    def window(self, size: int, step: int = 1) -> "NdStream":
        """Sliding windows over the stream axis.

        ``(T, *cell)`` becomes ``(T', size, *cell)``: time moves into the cell,
        which is how reductions over time work on a stream that never ends.
        """
        if size < 1 or step < 1:
            raise ValueError("window(size, step) needs size >= 1 and step >= 1")
        if self.bounded:
            if self.length < size:
                raise ShapeError(
                    f"window: size {size} is longer than the stream axis of "
                    f"shape {_fmt(self.shape)}"
                )
            length: Length = (self.length - size) // step + 1
        else:
            length = UNBOUNDED
        cell = self.cell_shape

        def windows(buf: Any) -> Any:
            if isinstance(buf, np.ndarray):
                view = sliding_window_view(buf, size, axis=0)
                return np.ascontiguousarray(np.moveaxis(view, -1, 1)[::step])
            xp = _namespace(buf)
            count = (buf.shape[0] - size) // step + 1
            rows = (np.arange(count)[:, None] * step + np.arange(size)[None, :]).reshape(-1)
            return xp.reshape(xp.take(buf, xp.asarray(rows), axis=0), (count, size, *cell))

        def make(its):
            buf = None
            skip = 0
            for chunk in its[0]:
                if skip:
                    if skip >= chunk.shape[0]:
                        skip -= chunk.shape[0]
                        continue
                    chunk = _rows(chunk, slice(skip, None))
                    skip = 0
                buf = chunk if buf is None else _namespace(chunk).concat([buf, chunk], axis=0)
                if buf.shape[0] < size:
                    continue
                out = windows(buf)
                yield out
                consumed = out.shape[0] * step
                if consumed > buf.shape[0]:
                    skip = consumed - buf.shape[0]
                    buf = None
                else:
                    buf = _rows(buf, slice(consumed, None))

        return self._derive(
            length, (size, *cell), self.dtype, make, "window", ("window", self, size, step)
        )

    def scan(self, fn: Callable[[Any, Any], Any], init: Any) -> "NdStream":
        """Running fold: emit ``state = fn(state, frame)`` for every frame."""
        xp = self.xp
        init_arr = xp.asarray(init)
        with np.errstate(all="ignore"):
            probe = xp.asarray(fn(init_arr, self._ones()))
        if tuple(probe.shape) != tuple(init_arr.shape):
            raise ShapeError(
                f"scan: fn returned shape {_fmt(probe.shape)} but the state has "
                f"shape {_fmt(init_arr.shape)}"
            )
        dtype = xp.result_type(init_arr.dtype, probe.dtype)

        def make(its):
            state = xp.astype(init_arr, dtype)
            for chunk in its[0]:
                states = []
                for i in range(chunk.shape[0]):
                    state = xp.astype(xp.asarray(fn(state, _rows(chunk, i))), dtype)
                    states.append(state)
                yield xp.stack(states)

        return self._derive(self.length, init_arr.shape, dtype, make, "scan")

    def cumsum(self) -> "NdStream":
        """Running sum along the stream axis."""
        xp = self.xp
        running = getattr(xp, "cumulative_sum", None) or xp.cumsum
        dtype = running(self._ones(1), axis=0).dtype

        def make(its):
            total = xp.zeros(self.cell_shape, dtype=dtype)
            for chunk in its[0]:
                out = running(chunk, axis=0) + total
                total = _rows(out, -1)
                yield out

        return self._derive(
            self.length, self.cell_shape, dtype, make, "cumsum", ("cumsum", self)
        )

    # --------------------------------------------------------------- cell ops

    def __getitem__(self, key: Any) -> "NdStream":
        """Index inside each frame. The first index must be ``:``."""
        if not isinstance(key, tuple):
            key = (key,)
        if not key or not (isinstance(key[0], slice) and key[0] == slice(None)):
            raise IndexError(
                "the first index addresses the stream axis and must be ':'; "
                "use .take(n) or .skip(n) to cut the stream"
            )
        full = key
        if len(key) < self.rank and not any(k is Ellipsis for k in key):
            full = (*key, Ellipsis)
        try:
            probe = self._ones(1)[full]
        except IndexError as exc:
            raise ShapeError(
                f"index {key!r} does not fit shape {_fmt(self.shape)}: {exc}"
            ) from None

        plan = None
        axis = len(key) - 1
        if (
            1 <= axis < self.rank
            and isinstance(key[-1], int)
            and not isinstance(key[-1], bool)
            and all(isinstance(k, slice) and k == slice(None) for k in key[:-1])
        ):
            plan = ("index", self, axis, key[-1] % self.cell_shape[axis - 1])

        def make(its):
            for chunk in its[0]:
                yield chunk[full]

        return self._derive(self.length, probe.shape[1:], self.dtype, make, "getitem", plan)

    def _reduce(self, label: str, axis: Any) -> Any:
        fn = getattr(self.xp, label)
        axes = _normalize_axes(label, axis, self.shape)
        if 0 in axes:
            if not self.bounded:
                raise UnboundedError(
                    f"{label}: axis 0 of shape {_fmt(self.shape)} never ends; reduce a "
                    f"window instead (.window(n).{label}(axis=1)) or use .scan()"
                )
            return fn(self.collect(), axis=axes)
        probe = fn(self._ones(1), axis=axes)

        def make(its):
            for chunk in its[0]:
                yield fn(chunk, axis=axes)

        plan = ("reduce", _REDUCE[label], self, axes[0]) if len(axes) == 1 else None
        return self._derive(self.length, probe.shape[1:], probe.dtype, make, label, plan)

    def sum(self, axis: Any) -> Any:
        return self._reduce("sum", axis)

    def mean(self, axis: Any) -> Any:
        return self._reduce("mean", axis)

    def std(self, axis: Any) -> Any:
        return self._reduce("std", axis)

    def var(self, axis: Any) -> Any:
        return self._reduce("var", axis)

    def min(self, axis: Any) -> Any:
        return self._reduce("min", axis)

    def max(self, axis: Any) -> Any:
        return self._reduce("max", axis)

    def __neg__(self) -> "NdStream":
        return _elementwise("neg", operator.neg, self)

    def __abs__(self) -> "NdStream":
        return _elementwise("abs", self.xp.abs, self)


# --------------------------------------------------------------------- sources


def array(data: Any, dtype: Any = None) -> NdStream:
    """A bounded stream over stored data. Axis 0 is the stream axis.

    ``data`` may be a NumPy array, anything NumPy can convert, or an array of
    another array-API library (JAX, CuPy, ...), which is then used as is.
    """
    if hasattr(data, "__array_namespace__"):
        xp = data.__array_namespace__()
        arr = data if dtype is None else xp.astype(data, _dtype(xp, dtype))
    else:
        xp = np
        arr = np.asarray(data, dtype=dtype)
    if arr.ndim == 0:
        raise ShapeError("array() needs at least one axis; axis 0 is the stream axis")

    def make(_):
        if arr.shape[0]:
            yield arr

    plan = ("source",) if _is_float64(xp, arr.dtype) else None
    return NdStream(arr.shape[0], arr.shape[1:], arr.dtype, [], make, "array", xp, plan)


def stream(
    source: Union[Iterable[Any], Callable[[], Iterable[Any]]],
    cell_shape: Sequence[int] = (),
    dtype: Any = float,
    length: Length = UNBOUNDED,
    xp: Any = np,
) -> NdStream:
    """A stream fed one frame at a time.

    ``source`` is an iterable of frames, or a zero-argument callable returning
    one. A plain iterator can be consumed only once; pass a callable if the
    stream should be re-runnable. ``xp`` is the array namespace frames are
    converted into (``numpy`` by default; ``jax.numpy`` and others work).
    """
    cell = tuple(int(d) for d in cell_shape)
    dt = _dtype(xp, dtype)

    def make(_):
        frames = source() if callable(source) else source
        for frame in frames:
            arr = xp.asarray(frame, dtype=dt)
            if tuple(arr.shape) != cell:
                raise ShapeError(
                    f"stream: got a frame of shape {_fmt(arr.shape)}, "
                    f"declared cell shape is {_fmt(cell)}"
                )
            yield xp.expand_dims(arr, axis=0)

    plan = ("source",) if _is_float64(xp, dt) else None
    return NdStream(length, cell, dt, [], make, "stream", xp, plan)


def spec(
    cell_shape: Sequence[int] = (),
    dtype: Any = float,
    length: Length = UNBOUNDED,
    xp: Any = np,
) -> NdStream:
    """A stream with a shape and no data, for checking a pipeline before it runs."""

    def make(_):
        raise RuntimeError("a spec() stream carries no data; it exists only for shape checks")
        yield  # pragma: no cover

    dt = _dtype(xp, dtype)
    plan = ("source",) if _is_float64(xp, dt) else None
    return NdStream(length, cell_shape, dt, [], make, "spec", xp, plan)


# ------------------------------------------------------------------ evaluation


def _run(root: NdStream) -> Iterator[Any]:
    """Build one iterator for ``root``, sharing nodes that are used more than once."""
    if root._plan is not None and _engine.enabled():
        return _engine.run(root)

    consumers: dict[int, int] = {}

    def count(node: NdStream) -> None:
        consumers[id(node)] = consumers.get(id(node), 0) + 1
        if consumers[id(node)] == 1:
            for parent in node._parents:
                count(parent)

    count(root)
    pool: dict[int, list[Iterator[Any]]] = {}

    def get(node: NdStream) -> Iterator[Any]:
        if id(node) not in pool:
            it = node._make([get(p) for p in node._parents])
            n = consumers[id(node)]
            pool[id(node)] = list(itertools.tee(it, n)) if n > 1 else [it]
        return pool[id(node)].pop()

    return get(root)


def _aligned(its: list[Iterator[Any]]) -> Iterator[tuple]:
    """Yield tuples of chunks cut to equal length along the stream axis."""
    if len(its) == 1:
        for chunk in its[0]:
            yield (chunk,)
        return
    bufs: list[Any] = [None] * len(its)
    while True:
        for i, it in enumerate(its):
            while bufs[i] is None or bufs[i].shape[0] == 0:
                try:
                    bufs[i] = next(it)
                except StopIteration:
                    return
        k = min(b.shape[0] for b in bufs)
        yield tuple(_rows(b, slice(None, k)) for b in bufs)
        bufs = [_rows(b, slice(k, None)) for b in bufs]


def _agree_length(label: str, streams: Sequence[NdStream]) -> Length:
    bounded = {s.length for s in streams if s.bounded}
    if len(bounded) > 1:
        shapes = " and ".join(_fmt(s.shape) for s in streams)
        raise ShapeError(f"{label}: stream axes have different lengths: {shapes}")
    return bounded.pop() if bounded else UNBOUNDED


def _agree_backend(label: str, streams: Sequence[NdStream]) -> Any:
    xp = streams[0].xp
    if any(s.xp is not xp for s in streams):
        raise TypeError(f"{label}: streams come from different array libraries")
    return xp


def _normalize_axes(label: str, axis: Any, shape: Sequence[Any]) -> tuple:
    axes = (axis,) if isinstance(axis, int) else tuple(axis)
    out = []
    for a in axes:
        if not -len(shape) <= a < len(shape):
            raise ShapeError(f"{label}: axis {a} is out of range for shape {_fmt(shape)}")
        out.append(a % len(shape))
    if len(set(out)) != len(out):
        raise ShapeError(f"{label}: repeated axis in {axes}")
    return tuple(sorted(out))


def _broadcast(label: str, what: str, shapes: Sequence[tuple]) -> tuple:
    try:
        return tuple(np.broadcast_shapes(*shapes))
    except ValueError:
        listed = " and ".join(_fmt(s) for s in shapes)
        raise ShapeError(f"{label}: {what} {listed} do not broadcast") from None


_PY_SCALARS = (bool, int, float, complex)


def _operands(xp: Any, args: Sequence[Any]) -> list:
    """Streams and Python scalars pass through; other constants become arrays."""
    return [
        a if isinstance(a, (NdStream, *_PY_SCALARS)) else xp.asarray(a)
        for a in args
    ]


def _const_shape(o: Any) -> tuple:
    return () if isinstance(o, _PY_SCALARS) else tuple(o.shape)


def _real_scalar(o: Any) -> float | None:
    """The value of a constant the engine can take as a plain float."""
    if isinstance(o, (int, float)) and not isinstance(o, bool):
        return float(o)
    if isinstance(o, np.ndarray) and o.ndim == 0 and o.dtype.kind in "iuf":
        return float(o)
    return None


# ------------------------------------------------------------------ elementwise


def _elementwise(label: str, fn: Callable[..., Any], *args: Any) -> NdStream:
    streams = [a for a in args if isinstance(a, NdStream)]
    if not streams:
        raise TypeError(f"{label}: at least one argument must be an NdStream")
    xp = _agree_backend(label, streams)
    ops = _operands(xp, args)
    is_stream = [isinstance(o, NdStream) for o in ops]
    length = _agree_length(label, streams)
    cell = _broadcast(
        label,
        "cell shapes",
        [o.cell_shape if s else _const_shape(o) for o, s in zip(ops, is_stream)],
    )
    rank = len(cell)

    def pad(chunk: Any) -> Any:
        extra = rank - (chunk.ndim - 1)
        if extra:
            return xp.reshape(chunk, (chunk.shape[0], *(1,) * extra, *chunk.shape[1:]))
        return chunk

    def run(chunks: Sequence[Any]) -> Any:
        it = iter(chunks)
        return fn(*[pad(next(it)) if s else o for o, s in zip(ops, is_stream)])

    with np.errstate(all="ignore"):
        try:
            probe = run([s._ones(1) for s in streams])
        except Exception as exc:
            raise ShapeError(f"{label}: cannot be applied to these operands: {exc}") from exc
    if tuple(probe.shape) != (1, *cell):
        raise ShapeError(
            f"{label}: expected the function to keep cell shape {_fmt(cell)}, "
            f"got {_fmt(tuple(probe.shape)[1:])}; use lift() for functions that change shape"
        )

    def make(its):
        for chunks in _aligned(its):
            yield run(chunks)

    plan = _elementwise_plan(label, ops, is_stream, xp, probe.dtype)
    return NdStream(length, cell, probe.dtype, streams, make, label, xp, plan)


def _elementwise_plan(label, ops, is_stream, xp, dtype) -> tuple | None:
    streams = [o for o, s in zip(ops, is_stream) if s]
    if not _is_float64(xp, dtype) or any(
        s._plan is None or not _is_float64(xp, s.dtype) for s in streams
    ):
        return None
    if label in _UNARY and len(ops) == 1:
        return ("unary", _UNARY[label], ops[0])
    if label in _BINARY and len(ops) == 2:
        a, b = ops
        if all(is_stream):
            return ("binary", _BINARY[label], a, b)
        scalar = _real_scalar(b if is_stream[0] else a)
        if scalar is not None:
            return ("scalar", _BINARY[label], streams[0], scalar, 0 if is_stream[0] else 1)
    return None


def apply(fn: Callable[..., Any], *args: Any) -> NdStream:
    """Apply a broadcasting, shape-preserving function (e.g. a NumPy ufunc)."""
    return _elementwise(getattr(fn, "__name__", "apply"), fn, *args)


def _namespace_function(name: str, attr: str | None = None) -> Callable[..., NdStream]:
    """An elementwise function looked up in the streams' own array namespace."""

    def wrapped(*args: Any) -> NdStream:
        streams = [a for a in args if isinstance(a, NdStream)]
        if not streams:
            raise TypeError(f"{name}: at least one argument must be an NdStream")
        return _elementwise(name, getattr(streams[0].xp, attr or name), *args)

    wrapped.__name__ = name
    wrapped.__doc__ = f"Elementwise ``{name}`` over streams and constants."
    return wrapped


sqrt = _namespace_function("sqrt")
exp = _namespace_function("exp")
log = _namespace_function("log")
absolute = _namespace_function("abs")
minimum = _namespace_function("minimum")
maximum = _namespace_function("maximum")
where = _namespace_function("where")


def _install_operators() -> None:
    binary = {
        "add": operator.add,
        "sub": operator.sub,
        "mul": operator.mul,
        "truediv": operator.truediv,
        "floordiv": operator.floordiv,
        "mod": operator.mod,
        "pow": operator.pow,
    }
    for name, fn in binary.items():
        def op(self, other, _fn=fn, _name=name):
            return _elementwise(_name, _fn, self, other)

        def rop(self, other, _fn=fn, _name=name):
            return _elementwise(_name, _fn, other, self)

        setattr(NdStream, f"__{name}__", op)
        setattr(NdStream, f"__r{name}__", rop)

    for name in ("lt", "le", "gt", "ge", "eq", "ne"):
        def cmp(self, other, _fn=getattr(operator, name), _name=name):
            return _elementwise(_name, _fn, self, other)

        setattr(NdStream, f"__{name}__", cmp)


_install_operators()


# ------------------------------------------------------------------------ lift


def lift(
    fn: Callable[..., Any] | None = None,
    *,
    rank: Union[int, Sequence[int]] = 0,
    out_shape: Sequence[int] | None = None,
    out_dtype: Any = None,
    vectorized: bool = False,
) -> Any:
    """Lift a function written for rank-``rank`` cells over every outer axis.

    ``fn`` sees the trailing ``rank`` axes of each argument (a vector for
    ``rank=1``, a matrix for ``rank=2``). All outer axes, including the stream
    axis, are mapped over automatically, and outer axes of several arguments
    broadcast against each other.

    The output cell shape is found by calling ``fn`` once on arrays of ones
    when the expression is built. Pass ``out_shape`` and ``out_dtype`` to skip
    that call. Set ``vectorized=True`` if ``fn`` already accepts extra leading
    axes (for example ``np.linalg.norm(..., axis=-1)``); it is then called once
    per chunk instead of once per cell.
    """
    if fn is None:
        return lambda f: lift(
            f, rank=rank, out_shape=out_shape, out_dtype=out_dtype, vectorized=vectorized
        )
    label = f"lift({getattr(fn, '__name__', 'fn')})"

    def lifted(*args: Any) -> NdStream:
        streams = [a for a in args if isinstance(a, NdStream)]
        if not streams:
            raise TypeError(f"{label}: at least one argument must be an NdStream")
        xp = _agree_backend(label, streams)
        ops = [a if isinstance(a, NdStream) else xp.asarray(a) for a in args]
        is_stream = [isinstance(o, NdStream) for o in ops]
        ranks = (rank,) * len(ops) if isinstance(rank, int) else tuple(rank)
        if len(ranks) != len(ops):
            raise TypeError(f"{label}: {len(ranks)} ranks given for {len(ops)} arguments")

        frames, cells = [], []
        for i, (o, s, r) in enumerate(zip(ops, is_stream, ranks)):
            inner = o.cell_shape if s else tuple(o.shape)
            if r > len(inner):
                hint = (
                    "; the stream axis cannot be part of a cell, "
                    "use .window(n) to bring time into the cell"
                    if s
                    else ""
                )
                raise ShapeError(
                    f"{label}: argument {i} must provide rank-{r} cells but has "
                    f"shape {_fmt(o.shape)}{hint}"
                )
            split = len(inner) - r
            frames.append(inner[:split])
            cells.append(inner[split:])
        frame = _broadcast(label, "frame shapes", frames)
        length = _agree_length(label, streams)

        if out_shape is None or out_dtype is None:
            with np.errstate(all="ignore"):
                try:
                    samples = [xp.ones(c, dtype=o.dtype) for c, o in zip(cells, ops)]
                    probe = xp.asarray(fn(*samples))
                except Exception as exc:
                    raise ShapeError(
                        f"{label}: could not infer the output shape from a sample call "
                        f"({exc}); pass out_shape= and out_dtype="
                    ) from exc
            o_shape = tuple(out_shape) if out_shape is not None else tuple(probe.shape)
            o_dtype = _dtype(xp, out_dtype) if out_dtype is not None else probe.dtype
        else:
            o_shape, o_dtype = tuple(out_shape), _dtype(xp, out_dtype)

        def spread(x: Any, s: bool, fr: tuple, cell: tuple, k: int) -> Any:
            lead = (k,) if s else (1,)
            x = xp.reshape(x, (*lead, *(1,) * (len(frame) - len(fr)), *fr, *cell))
            return xp.broadcast_to(x, (k, *frame, *cell))

        def run(chunks: Sequence[Any]) -> Any:
            k = chunks[0].shape[0]
            it = iter(chunks)
            arrs = [
                spread(next(it) if s else o, s, fr, cell, k)
                for o, s, fr, cell in zip(ops, is_stream, frames, cells)
            ]
            expect = (k, *frame, *o_shape)
            if vectorized:
                out = xp.asarray(fn(*arrs))
                if tuple(out.shape) != expect:
                    raise ShapeError(
                        f"{label}: vectorized fn returned shape {_fmt(out.shape)}, "
                        f"expected {_fmt(expect)}"
                    )
                return out
            n = k * math.prod(frame)
            flats = [xp.reshape(a, (n, *cell)) for a, cell in zip(arrs, cells)]
            if xp is np:
                out = np.empty((n, *o_shape), o_dtype)
                for j in range(n):
                    out[j] = fn(*[_rows(f, j) for f in flats])
            else:
                out = xp.stack(
                    [xp.astype(xp.asarray(fn(*[_rows(f, j) for f in flats])), o_dtype) for j in range(n)]
                )
            return xp.reshape(out, expect)

        def make(its):
            for chunks in _aligned(its):
                yield run(chunks)

        return NdStream(length, (*frame, *o_shape), o_dtype, streams, make, label, xp)

    lifted.__name__ = getattr(fn, "__name__", "lifted")
    lifted.__doc__ = fn.__doc__
    return lifted
