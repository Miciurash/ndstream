# ndstream (Python)

N-dimensional arrays whose first axis may never end. Write numeric logic once
and run it on stored history or on a live feed, with shape errors caught before
any data flows.

Status: early prototype (0.4.0). Not published to PyPI. No license chosen yet.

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

## Live market data

`examples/live_btc.py` runs one feature function on Coinbase's public trade
feed for BTC, ETH and SOL, saves the trades, then runs the same function on
the recording and checks the results against a separate NumPy implementation.

```bash
pip install websockets
PYTHONPATH=src python3 examples/live_btc.py --seconds 180 --record trades.jsonl
PYTHONPATH=src python3 examples/live_btc.py --replay examples/data/coinbase_trades.jsonl
```

`nd.bars` turns irregular trades into one frame per fixed interval, using the
time carried in each trade and never the clock, so a recording replays to the
same frames the live feed produced:

```python
ticks = ((time, symbol_index, price, size) for ...)          # any iterable
x = nd.stream(nd.bars(ticks, every=1.0, symbols=3), cell_shape=(3, 7))
close = x[:, :, 3]                                           # see nd.BAR_FIELDS
```

One run on 2026-12-20 (200 s, 2,060 trades, 198 one-second bars, 168 signal
frames of 5 signals x 3 assets, recorded in `examples/data`):

| Compared | Result |
|---|---|
| Live feed vs the recording replayed frame by frame | identical |
| Frame by frame vs one stored array | identical |
| Rust engine vs NumPy | identical |
| ndstream vs hand-written NumPy | identical |

Compute time per frame on replay was 39 us (median) with the engine and 87 us
on NumPy; during the live run it was 292 us (median) and 4.3 ms (99th
percentile). This is one short run on three liquid products. It shows the
live and stored paths agree; it says nothing about whether the signals are
worth trading.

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

With the engine loaded, every stretch of engine operations on float64 NumPy
data runs on the `ndstream` Rust crate, which fuses chains of elementwise
operations into a single pass and splits large chunks across threads. The
engine is off until you load it.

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
- **Everything else runs on NumPy, one step at a time:** `lift`, `scan`,
  `nd.where`, comparisons, slices inside a frame, array constants, and steps
  on non-float64 data. Such a step keeps only itself off the engine: the
  engine stretches before and after it still run in Rust, and the two sides
  pass chunks to each other. A single-pass source read by both is read once.
- **Short stretches stay on NumPy.** Moving chunks into and out of the engine
  costs a copy each way, so a stretch of fewer than 2 engine steps is left
  where it is. Change that with `nd.use_engine(path, min_steps=n)`.
- **Results agree** with the NumPy path to within floating-point rounding; the
  test suite runs every behaviour test on both.

### Seeing where a pipeline runs

```python
print(nd.explain(pipeline))
# 15 of 16 steps on the engine (2 stretches), 1 on the array backend.
#   engine   mul -> (∞, 8)
#   ...
#   backend  lift -> (∞, 8): not an engine operation
```

- `nd.explain(stream)` evaluates nothing and works with or without the engine
  loaded. The result has `mode` (`"engine"`, `"mixed"` or `"backend"`),
  `engine_steps`, `backend_steps` with a reason for each, and `stretches`.
- `nd.use_engine(path, warn=True)` emits an `EngineFallbackWarning` naming
  every step that ran on NumPy, each time such a pipeline runs.

### Measured speed

On a 10-core Apple Silicon laptop with `examples/bench.py` (best of 5):

| Pipeline | Steps on engine | NumPy | Engine | Speedup |
|---|---|---|---|---|
| Elementwise chain, 4M x 8 | 13 of 13 | 179 ms | 47 ms | 3.8x |
| Row reductions, 4M x 8 | 6 of 6 | 111 ms | 28 ms | 3.9x |
| Rolling z-score, 1M x 8 | 7 of 7 | 261 ms | 70 ms | 3.7x |
| Rolling z-score, live, 20k frames x 8 | 7 of 7 | 543 ms | 161 ms | 3.4x |
| `where` between two chains, 4M x 8 | 17 of 19 | 279 ms | 94 ms | 3.0x |
| Lifted `np.sort` between two chains, 200k x 8 | 15 of 16 | 180 ms | 177 ms | 1.0x |
| The same, live, 20k frames x 8 | 15 of 16 | 638 ms | 414 ms | 1.5x |
| One multiplication, 4M x 8, forced onto the engine | 1 of 1 | 8 ms | 19 ms | 0.4x |

What the last four rows show:

- **A cheap NumPy step between engine stretches costs little.** The `where`
  pipeline keeps most of the speedup.
- **`lift` with a Python function gains nothing on stored data.** The function
  is called once per cell in Python, and that call dominates the run however
  fast the steps around it are. The engine does not speed up `lift` itself.
- **A single step is slower on the engine** than on NumPy, which is why short
  stretches are not moved.

## API

| Call | What it does |
|---|---|
| `nd.array(data)` | Bounded stream over stored data (NumPy, JAX, ...) |
| `nd.stream(source, cell_shape, xp=np)` | Stream fed one frame at a time |
| `nd.spec(cell_shape)` | Shape-only stream for checking a pipeline |
| `nd.bars(ticks, every, symbols)` | Timestamped trades to one frame per fixed interval |
| `nd.stack(streams)` | Join streams along a new cell axis |
| `+ - * / ** < ==`, `nd.sqrt`, `nd.where`, `nd.apply(fn, ...)` | Elementwise, broadcasting over cells |
| `nd.lift(fn, rank=k)` | Map a rank-`k` cell function over all outer axes |
| `.sum/.mean/.std/.var/.min/.max(axis)` | Reduce an axis (axis 0 only if bounded) |
| `.window(size, step)` | Sliding windows: moves time into the cell |
| `.scan(fn, init)`, `.cumsum()` | Running state along the stream axis |
| `.take(n)`, `.skip(n)`, `x[:, i]` | Cut the stream axis; index inside frames |
| `.collect()`, `.to_numpy()`, `iter(x)`, `.chunks()` | Get data out |
| `nd.use_engine(path)`, `nd.engine_info()` | Switch the Rust engine on or off |
| `nd.explain(x)` | Report which steps run on the engine and why the others do not |

## Limits

- Pull-based. There is no async source yet; the live example blocks on a
  synchronous websocket client.
- A source built from a plain iterator can be consumed once.
- `lift` finds the output shape by calling the function once on ones; pass
  `out_shape=` and `out_dtype=` if that call is not safe.
- Shapes are checked when the expression is built, not by a static type
  checker: Python's type system cannot do arithmetic on dimensions.
- The engine is loaded from a path; it is not bundled as a wheel.
- `nd.bars` drops trades older than the bar in progress (and counts them); it
  does not wait for or reorder late data. There is no other alignment by
  timestamp.

## Tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests
```

The engine tests are skipped unless the Rust library is built, and the JAX and
`array_api_strict` tests are skipped unless those packages are installed.
