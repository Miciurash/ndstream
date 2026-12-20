# ndstream (Rust)

N-dimensional arrays whose first axis may never end. Write numeric logic once
and run it on stored history or on a live feed, with shape errors returned
before any data flows.

Status: early prototype (0.1.0). Not published to crates.io. No license chosen
yet. No dependencies beyond `std`.

## The idea

An `NdStream` has a shape like `(T, 4, 3)`.

- **Axis 0 is the stream axis.** It is `Len::Bounded(n)` for stored data, or
  `Len::Unbounded` for a live feed.
- **The other axes are the cell shape** of one frame.
- **Operations lift automatically.** Arithmetic broadcasts over cells, and
  `lift` maps a function written for small cells over every outer axis.
- **Shapes are checked when an expression is built.** Every building method
  returns `Result`, so a mismatch is an `Err` before the pipeline runs.

The model comes from ShapeRank's "every value is a multi-dimensional stream"
and from APL-style rank polymorphism. No ShapeRank code is used.

## Example

```rust
use ndstream::{NdStream, Result};

fn zscore(x: &NdStream) -> Result<NdStream> {
    let w = x.window(5, 1)?;                 // (T, sensors) -> (T', 5, sensors)
    let spread = w.std(1)?.add(1e-9)?;
    w.index(1, 4)?.sub(&w.mean(1)?)?.div(&spread)
}

zscore(&NdStream::from_vec(&[1000, 3], history)?)?.collect()?;   // stored history
zscore(&NdStream::from_frames(&[3], feed)?)?.frames();           // live feed
zscore(&NdStream::spec(&[3])?)?;                                 // NdStream(∞, 3)
```

Run the full version with `cargo run --example anomaly`.

## API

| Call | What it does |
|---|---|
| `NdStream::from_vec(shape, data)` | Bounded stream over stored data |
| `NdStream::from_frames(cell, iter)` | Live stream, one frame at a time, run once |
| `NdStream::from_fn(cell, \|\| iter)` | Live stream that can be re-run |
| `NdStream::spec(cell)` | Shape-only stream for checking a pipeline |
| `map`, `zip_with`, `add`, `sub`, `mul`, `div` | Elementwise; cells broadcast; right side is a stream or `f64` |
| `lift(rank, out_shape, f)` | Map a rank-`rank` cell function over all outer axes |
| `reduce`, `sum`, `mean`, `std`, `min`, `max`, `index` | Work along one cell axis |
| `window(size, step)` | Sliding windows: moves time into the cell |
| `scan(state_shape, init, f)` | Running state along the stream axis |
| `take(n)`, `skip(n)` | Cut the stream axis |
| `collect()`, `frames()`, `chunks()` | Get data out |

Axis numbers count from the stream axis, so the first cell axis is 1.

## Limits

- `f64` only, single-threaded, pull-based. No SIMD or parallelism yet.
- No operator overloading: arithmetic is by method, because it can fail.
- Shapes are checked at build time, not by the type system.
- A source that yields a frame of the wrong size panics while running.
- No handling of late or out-of-order data, and no alignment by timestamp.

## Tests

```bash
cargo test
```
