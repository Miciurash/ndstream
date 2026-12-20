# ndstream (Python)

N-dimensional arrays whose first axis may never end. Write numeric logic once
and run it on stored history or on a live feed, with shape errors caught before
any data flows.

Status: early prototype (0.1.0). Not published to PyPI. No license chosen yet.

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

## API

| Call | What it does |
|---|---|
| `nd.array(data)` | Bounded stream over stored data |
| `nd.stream(source, cell_shape)` | Stream fed one frame at a time |
| `nd.spec(cell_shape)` | Shape-only stream for checking a pipeline |
| `+ - * / ** < ==`, `nd.sqrt`, `nd.where`, `nd.apply(fn, ...)` | Elementwise, broadcasting over cells |
| `nd.lift(fn, rank=k)` | Map a rank-`k` cell function over all outer axes |
| `.sum/.mean/.std/.var/.min/.max(axis)` | Reduce an axis (axis 0 only if bounded) |
| `.window(size, step)` | Sliding windows: moves time into the cell |
| `.scan(fn, init)`, `.cumsum()` | Running state along the stream axis |
| `.take(n)`, `.skip(n)`, `x[:, i]` | Cut the stream axis; index inside frames |
| `.to_numpy()`, `iter(x)`, `.chunks()` | Get data out |

## Limits

- Pull-based and single-threaded. There is no async source yet.
- A source built from a plain iterator can be consumed once.
- `lift` finds the output shape by calling the function once on ones; pass
  `out_shape=` and `out_dtype=` if that call is not safe.
- No handling of late or out-of-order data, and no alignment by timestamp.

## Tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests
```
