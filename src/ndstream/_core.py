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
"""

from __future__ import annotations

import itertools
import math
from typing import Any, Callable, Iterable, Iterator, Sequence, Union

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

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


class NdStream:
    """An N-dimensional array whose first axis is a bounded or unbounded stream."""

    __slots__ = ("length", "cell_shape", "dtype", "_parents", "_make", "_label")
    __array_ufunc__ = None  # make `ndarray <op> NdStream` defer to NdStream
    __hash__ = object.__hash__

    def __init__(
        self,
        length: Length,
        cell_shape: Sequence[int],
        dtype: Any,
        parents: Sequence["NdStream"],
        make: Callable[[list[Iterator[np.ndarray]]], Iterator[np.ndarray]],
        label: str,
    ) -> None:
        self.length = length
        self.cell_shape = tuple(int(d) for d in cell_shape)
        self.dtype = np.dtype(dtype)
        self._parents = tuple(parents)
        self._make = make
        self._label = label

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

    # ------------------------------------------------------------- evaluation

    def chunks(self) -> Iterator[np.ndarray]:
        """Iterate over chunks of shape ``(k, *cell_shape)`` as data arrives."""
        return _run(self)

    def __iter__(self) -> Iterator[np.ndarray]:
        """Iterate over frames, each of shape ``cell_shape``."""
        for chunk in _run(self):
            yield from chunk

    def to_numpy(self) -> np.ndarray:
        """Collect a bounded stream into one array."""
        if not self.bounded:
            raise UnboundedError(
                f"cannot collect a stream of shape {_fmt(self.shape)}; "
                "bound it first with .take(n)"
            )
        parts = list(_run(self))
        if not parts:
            return np.empty((0, *self.cell_shape), self.dtype)
        return np.concatenate(parts, axis=0)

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
                if len(chunk) >= remaining:
                    yield chunk[:remaining]
                    return
                yield chunk
                remaining -= len(chunk)

        return NdStream(length, self.cell_shape, self.dtype, [self], make, "take")

    def skip(self, n: int) -> "NdStream":
        """Everything after the first ``n`` frames."""
        if n < 0:
            raise ValueError("skip(n) needs n >= 0")
        length = UNBOUNDED if not self.bounded else max(0, self.length - n)

        def make(its):
            remaining = n
            for chunk in its[0]:
                if remaining >= len(chunk):
                    remaining -= len(chunk)
                    continue
                yield chunk[remaining:]
                remaining = 0

        return NdStream(length, self.cell_shape, self.dtype, [self], make, "skip")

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

        def make(its):
            buf = None
            skip = 0
            for chunk in its[0]:
                if skip:
                    if skip >= len(chunk):
                        skip -= len(chunk)
                        continue
                    chunk = chunk[skip:]
                    skip = 0
                buf = chunk if buf is None else np.concatenate([buf, chunk])
                if len(buf) < size:
                    continue
                view = sliding_window_view(buf, size, axis=0)
                out = np.moveaxis(view, -1, 1)[::step]
                yield np.ascontiguousarray(out)
                consumed = len(out) * step
                if consumed > len(buf):
                    skip = consumed - len(buf)
                    buf = None
                else:
                    buf = buf[consumed:]

        return NdStream(
            length, (size, *self.cell_shape), self.dtype, [self], make, "window"
        )

    def scan(self, fn: Callable[[np.ndarray, np.ndarray], Any], init: Any) -> "NdStream":
        """Running fold: emit ``state = fn(state, frame)`` for every frame."""
        init_arr = np.asarray(init)
        with np.errstate(all="ignore"):
            probe = np.asarray(fn(init_arr, np.ones(self.cell_shape, self.dtype)))
        if probe.shape != init_arr.shape:
            raise ShapeError(
                f"scan: fn returned shape {_fmt(probe.shape)} but the state has "
                f"shape {_fmt(init_arr.shape)}"
            )
        dtype = np.result_type(init_arr.dtype, probe.dtype)

        def make(its):
            state = init_arr.astype(dtype)
            for chunk in its[0]:
                out = np.empty((len(chunk), *state.shape), dtype)
                for i, frame in enumerate(chunk):
                    state = np.asarray(fn(state, frame), dtype)
                    out[i] = state
                yield out

        return NdStream(self.length, init_arr.shape, dtype, [self], make, "scan")

    def cumsum(self) -> "NdStream":
        """Running sum along the stream axis."""
        dtype = np.cumsum(np.ones((1, *self.cell_shape), self.dtype), axis=0).dtype

        def make(its):
            total = np.zeros(self.cell_shape, dtype)
            for chunk in its[0]:
                out = np.cumsum(chunk, axis=0, dtype=dtype) + total
                total = out[-1]
                yield out

        return NdStream(self.length, self.cell_shape, dtype, [self], make, "cumsum")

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
        try:
            probe = np.ones((1, *self.cell_shape), self.dtype)[key]
        except IndexError as exc:
            raise ShapeError(f"index {key!r} does not fit shape {_fmt(self.shape)}: {exc}") from None

        def make(its):
            for chunk in its[0]:
                yield chunk[key]

        return NdStream(self.length, probe.shape[1:], self.dtype, [self], make, "getitem")

    def _reduce(self, label: str, npfn: Callable[..., Any], axis: Any) -> Any:
        axes = _normalize_axes(label, axis, self.shape)
        if 0 in axes:
            if not self.bounded:
                raise UnboundedError(
                    f"{label}: axis 0 of shape {_fmt(self.shape)} never ends; reduce a "
                    f"window instead (.window(n).{label}(axis=1)) or use .scan()"
                )
            return npfn(self.to_numpy(), axis=axes)
        probe = npfn(np.ones((1, *self.cell_shape), self.dtype), axis=axes)

        def make(its):
            for chunk in its[0]:
                yield npfn(chunk, axis=axes)

        return NdStream(self.length, probe.shape[1:], probe.dtype, [self], make, label)

    def sum(self, axis: Any) -> Any:
        return self._reduce("sum", np.sum, axis)

    def mean(self, axis: Any) -> Any:
        return self._reduce("mean", np.mean, axis)

    def std(self, axis: Any) -> Any:
        return self._reduce("std", np.std, axis)

    def var(self, axis: Any) -> Any:
        return self._reduce("var", np.var, axis)

    def min(self, axis: Any) -> Any:
        return self._reduce("min", np.min, axis)

    def max(self, axis: Any) -> Any:
        return self._reduce("max", np.max, axis)

    def __neg__(self) -> "NdStream":
        return _elementwise("neg", np.negative, self)

    def __abs__(self) -> "NdStream":
        return _elementwise("abs", np.abs, self)


# --------------------------------------------------------------------- sources


def array(data: Any, dtype: Any = None) -> NdStream:
    """A bounded stream over stored data. Axis 0 is the stream axis."""
    arr = np.asarray(data, dtype=dtype)
    if arr.ndim == 0:
        raise ShapeError("array() needs at least one axis; axis 0 is the stream axis")

    def make(_):
        if len(arr):
            yield arr

    return NdStream(arr.shape[0], arr.shape[1:], arr.dtype, [], make, "array")


def stream(
    source: Union[Iterable[Any], Callable[[], Iterable[Any]]],
    cell_shape: Sequence[int] = (),
    dtype: Any = float,
    length: Length = UNBOUNDED,
) -> NdStream:
    """A stream fed one frame at a time.

    ``source`` is an iterable of frames, or a zero-argument callable returning
    one. A plain iterator can be consumed only once; pass a callable if the
    stream should be re-runnable.
    """
    cell = tuple(int(d) for d in cell_shape)
    dt = np.dtype(dtype)

    def make(_):
        frames = source() if callable(source) else source
        for frame in frames:
            arr = np.asarray(frame, dtype=dt)
            if arr.shape != cell:
                raise ShapeError(
                    f"stream: got a frame of shape {_fmt(arr.shape)}, "
                    f"declared cell shape is {_fmt(cell)}"
                )
            yield arr[None]

    return NdStream(length, cell, dt, [], make, "stream")


def spec(cell_shape: Sequence[int] = (), dtype: Any = float, length: Length = UNBOUNDED) -> NdStream:
    """A stream with a shape and no data, for checking a pipeline before it runs."""

    def make(_):
        raise RuntimeError("a spec() stream carries no data; it exists only for shape checks")
        yield  # pragma: no cover

    return NdStream(length, cell_shape, dtype, [], make, "spec")


# ------------------------------------------------------------------ evaluation


def _run(root: NdStream) -> Iterator[np.ndarray]:
    """Build one iterator for ``root``, sharing nodes that are used more than once."""
    consumers: dict[int, int] = {}

    def count(node: NdStream) -> None:
        consumers[id(node)] = consumers.get(id(node), 0) + 1
        if consumers[id(node)] == 1:
            for parent in node._parents:
                count(parent)

    count(root)
    pool: dict[int, list[Iterator[np.ndarray]]] = {}

    def get(node: NdStream) -> Iterator[np.ndarray]:
        if id(node) not in pool:
            it = node._make([get(p) for p in node._parents])
            n = consumers[id(node)]
            pool[id(node)] = list(itertools.tee(it, n)) if n > 1 else [it]
        return pool[id(node)].pop()

    return get(root)


def _aligned(its: list[Iterator[np.ndarray]]) -> Iterator[tuple]:
    """Yield tuples of chunks cut to equal length along the stream axis."""
    if len(its) == 1:
        for chunk in its[0]:
            yield (chunk,)
        return
    bufs: list[Any] = [None] * len(its)
    while True:
        for i, it in enumerate(its):
            while bufs[i] is None or len(bufs[i]) == 0:
                try:
                    bufs[i] = next(it)
                except StopIteration:
                    return
        k = min(len(b) for b in bufs)
        yield tuple(b[:k] for b in bufs)
        bufs = [b[k:] for b in bufs]


def _agree_length(label: str, streams: Sequence[NdStream]) -> Length:
    bounded = {s.length for s in streams if s.bounded}
    if len(bounded) > 1:
        shapes = " and ".join(_fmt(s.shape) for s in streams)
        raise ShapeError(f"{label}: stream axes have different lengths: {shapes}")
    return bounded.pop() if bounded else UNBOUNDED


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


# ------------------------------------------------------------------ elementwise


def _elementwise(label: str, fn: Callable[..., Any], *args: Any) -> NdStream:
    ops = [a if isinstance(a, NdStream) else np.asarray(a) for a in args]
    is_stream = [isinstance(o, NdStream) for o in ops]
    streams = [o for o in ops if isinstance(o, NdStream)]
    if not streams:
        raise TypeError(f"{label}: at least one argument must be an NdStream")
    length = _agree_length(label, streams)
    cell = _broadcast(
        label, "cell shapes", [o.cell_shape if s else o.shape for o, s in zip(ops, is_stream)]
    )
    rank = len(cell)

    def pad(chunk: np.ndarray) -> np.ndarray:
        extra = rank - (chunk.ndim - 1)
        if extra:
            return chunk.reshape(chunk.shape[:1] + (1,) * extra + chunk.shape[1:])
        return chunk

    def run(chunks: Sequence[np.ndarray]) -> np.ndarray:
        it = iter(chunks)
        return np.asarray(fn(*[pad(next(it)) if s else o for o, s in zip(ops, is_stream)]))

    with np.errstate(all="ignore"):
        try:
            probe = run([np.ones((1, *s.cell_shape), s.dtype) for s in streams])
        except Exception as exc:
            raise ShapeError(f"{label}: cannot be applied to these operands: {exc}") from exc
    if probe.shape != (1, *cell):
        raise ShapeError(
            f"{label}: expected the function to keep cell shape {_fmt(cell)}, "
            f"got {_fmt(probe.shape[1:])}; use lift() for functions that change shape"
        )

    def make(its):
        for chunks in _aligned(its):
            yield run(chunks)

    return NdStream(length, cell, probe.dtype, streams, make, label)


def apply(fn: Callable[..., Any], *args: Any) -> NdStream:
    """Apply a broadcasting, shape-preserving function (e.g. a NumPy ufunc)."""
    return _elementwise(getattr(fn, "__name__", "apply"), fn, *args)


def _install_operators() -> None:
    binary = {
        "add": np.add,
        "sub": np.subtract,
        "mul": np.multiply,
        "truediv": np.true_divide,
        "floordiv": np.floor_divide,
        "mod": np.mod,
        "pow": np.power,
    }
    for name, fn in binary.items():
        def op(self, other, _fn=fn, _name=name):
            return _elementwise(_name, _fn, self, other)

        def rop(self, other, _fn=fn, _name=name):
            return _elementwise(_name, _fn, other, self)

        setattr(NdStream, f"__{name}__", op)
        setattr(NdStream, f"__r{name}__", rop)

    compare = {
        "lt": np.less,
        "le": np.less_equal,
        "gt": np.greater,
        "ge": np.greater_equal,
        "eq": np.equal,
        "ne": np.not_equal,
    }
    for name, fn in compare.items():
        def cmp(self, other, _fn=fn, _name=name):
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
        ops = [a if isinstance(a, NdStream) else np.asarray(a) for a in args]
        is_stream = [isinstance(o, NdStream) for o in ops]
        streams = [o for o in ops if isinstance(o, NdStream)]
        if not streams:
            raise TypeError(f"{label}: at least one argument must be an NdStream")
        ranks = (rank,) * len(ops) if isinstance(rank, int) else tuple(rank)
        if len(ranks) != len(ops):
            raise TypeError(f"{label}: {len(ranks)} ranks given for {len(ops)} arguments")

        frames, cells = [], []
        for i, (o, s, r) in enumerate(zip(ops, is_stream, ranks)):
            inner = o.cell_shape if s else o.shape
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
                    probe = np.asarray(fn(*[np.ones(c, o.dtype) for c, o in zip(cells, ops)]))
                except Exception as exc:
                    raise ShapeError(
                        f"{label}: could not infer the output shape from a sample call "
                        f"({exc}); pass out_shape= and out_dtype="
                    ) from exc
            o_shape = tuple(out_shape) if out_shape is not None else probe.shape
            o_dtype = np.dtype(out_dtype) if out_dtype is not None else probe.dtype
        else:
            o_shape, o_dtype = tuple(out_shape), np.dtype(out_dtype)

        def spread(x: np.ndarray, s: bool, fr: tuple, cell: tuple, k: int) -> np.ndarray:
            lead = (k,) if s else (1,)
            x = x.reshape(lead + (1,) * (len(frame) - len(fr)) + fr + cell)
            return np.broadcast_to(x, (k, *frame, *cell))

        def run(chunks: Sequence[np.ndarray]) -> np.ndarray:
            k = len(chunks[0])
            it = iter(chunks)
            arrs = [
                spread(next(it) if s else o, s, fr, cell, k)
                for o, s, fr, cell in zip(ops, is_stream, frames, cells)
            ]
            expect = (k, *frame, *o_shape)
            if vectorized:
                out = np.asarray(fn(*arrs))
                if out.shape != expect:
                    raise ShapeError(
                        f"{label}: vectorized fn returned shape {_fmt(out.shape)}, "
                        f"expected {_fmt(expect)}"
                    )
                return out
            n = k * math.prod(frame)
            flats = [a.reshape((n, *cell)) for a, cell in zip(arrs, cells)]
            out = np.empty((n, *o_shape), o_dtype)
            for j in range(n):
                out[j] = fn(*[f[j] for f in flats])
            return out.reshape(expect)

        def make(its):
            for chunks in _aligned(its):
                yield run(chunks)

        return NdStream(length, (*frame, *o_shape), o_dtype, streams, make, label)

    lifted.__name__ = getattr(fn, "__name__", "lifted")
    lifted.__doc__ = fn.__doc__
    return lifted
