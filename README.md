# ndstream (Python)

N-dimensional arrays whose first axis may never end. Write numeric logic once
and run it on stored history or on a live feed, with shape errors caught before
any data flows.

Status: early prototype (0.2.0). Not published to PyPI. No license chosen yet.

## The idea

An `NdStream` has a shape like `(T, 4, 3)`.

- **Axis 0 is the stream axis.** It is a known length for stored data, or `∞`
  for a live feed.
- **The other axes are the cell shape** of one frame.
- **Operations lift automatically.** Arithmetic broadcasts over cells, and
  `lift` maps a function written for small cells over every outer axis.
- **Shapes are checked when an expression is built**, not when it runs.

The model comes from ShapeRank's "every value is a multi-dimensional stream"
and from APL-style rank polymorphism. No ShapeRank code is used.

## Example

```python
import numpy as np
import ndstream as nd

def zscore(x):
    w = x.window(5)                      # (T, sensors) -> (T', 5, sensors)
    return (w[:, -1] - w.mean(axis=1)) / (w.std(axis=1) + 1e-9)

zscore(nd.array(history)).to_numpy()     # stored history
for frame in zscore(nd.stream(feed, cell_shape=(3,))):   # live feed
    ...

zscore(nd.spec(cell_shape=(3,)))         # NdStream(shape=(∞, 3), dtype=float64)
zscore(nd.spec(cell_shape=(3,))) * np.ones(4)   # ShapeError, before any data
```

Run the full version with `PYTHONPATH=src python3 examples/anomaly.py`.

## Array libraries: NumPy, JAX and others

ndstream talks to arrays through the Python array API standard, so data stays
in the library, and on the device, it came from.

```python
import jax, jax.numpy as jnp

z = zscore(nd.array(jnp.asarray(history)))          # chunks are JAX arrays
live = nd.stream(feed, cell_shape=(3,), xp=jnp)     # frames become JAX arrays
jax.grad(lambda k: jnp.sum((nd.array(x) * k).sum(axis=1).collect()))(2.0)
```

- `.collect()` returns an array of the stream's own library; `.to_numpy()`
  always converts to NumPy.
- Tested against JAX and against `array_api_strict`, which implements the
  standard and nothing else.
- Pipelines are not `jit`-compiled as a whole; each chunk operation is an
  ordinary call into the library.

## Rust engine

A pipeline of float64 NumPy data that uses only engine operations runs on the
`ndstream` Rust crate instead. The engine fuses chains of elementwise
operations into a single pass and splits large chunks across threads.

```bash
cargo build --release --manifest-path ../ndstream-rs/Cargo.toml
```

```python
nd.use_engine("../ndstream-rs/target/release/libndstream.dylib")   # or set NDSTREAM_ENGINE
nd.engine_info()      # {'path': ..., 'threads': 10}
nd.use_engine(False)  # back to NumPy
```

- **Engine operations:** `+ - * / **`, `abs`, negation, `nd.sqrt/exp/log`,
  `nd.minimum/maximum`, single-axis `sum/mean/std/var/min/max`, `x[:, i]`,
  `window`, `take`, `skip`, `cumsum`, with streams or plain numbers as operands.
- **Everything else stays on NumPy:** `lift`, `scan`, `nd.where`, comparisons,
  slices inside a frame, array constants, and any non-float64 data. A pipeline
  that contains one of these runs entirely on NumPy.
- **Results agree** with the NumPy path to within floating-point rounding; the
  test suite runs every behaviour test on both.

Measured on a 10-core Apple Silicon laptop with `examples/bench.py` (best of 5):

| Pipeline | NumPy | Engine | Speedup |
|---|---|---|---|
| Elementwise chain, 4M x 8 | 183 ms | 47 ms | 3.9x |
| Row reductions, 4M x 8 | 111 ms | 29 ms | 3.8x |
| Rolling z-score, 1M x 8 | 259 ms | 75 ms | 3.5x |
| Rolling z-score, live, 20k frames x 8 | 553 ms | 157 ms | 3.5x |

## API

| Call | What it does |
|---|---|
| `nd.array(data)` | Bounded stream over stored data (NumPy, JAX, ...) |
| `nd.stream(source, cell_shape, xp=np)` | Stream fed one frame at a time |
| `nd.spec(cell_shape)` | Shape-only stream for checking a pipeline |
| `+ - * / ** < ==`, `nd.sqrt`, `nd.where`, `nd.apply(fn, ...)` | Elementwise, broadcasting over cells |
| `nd.lift(fn, rank=k)` | Map a rank-`k` cell function over all outer axes |
| `.sum/.mean/.std/.var/.min/.max(axis)` | Reduce an axis (axis 0 only if bounded) |
| `.window(size, step)` | Sliding windows: moves time into the cell |
| `.scan(fn, init)`, `.cumsum()` | Running state along the stream axis |
| `.take(n)`, `.skip(n)`, `x[:, i]` | Cut the stream axis; index inside frames |
| `.collect()`, `.to_numpy()`, `iter(x)`, `.chunks()` | Get data out |
| `nd.use_engine(path)`, `nd.engine_info()` | Switch the Rust engine on or off |

## Limits

- Pull-based. There is no async source yet.
- A source built from a plain iterator can be consumed once.
- `lift` finds the output shape by calling the function once on ones; pass
  `out_shape=` and `out_dtype=` if that call is not safe.
- Shapes are checked when the expression is built, not by a static type
  checker: Python's type system cannot do arithmetic on dimensions.
- The engine is loaded from a path; it is not bundled as a wheel.
- No handling of late or out-of-order data, and no alignment by timestamp.

## Tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests
```

The engine tests are skipped unless the Rust library is built, and the JAX and
`array_api_strict` tests are skipped unless those packages are installed.
