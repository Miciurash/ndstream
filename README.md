# ndstream (Rust)

The engine for ndstream: N-dimensional arrays whose first axis may never end.
Write numeric logic once and run it on stored history or on a live feed, with
shape errors returned before any data flows.

Status: early prototype (0.3.0). Not published to crates.io. No license chosen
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

## What the engine does

- **Fuses elementwise chains.** `x.mul(2.0)?.add(1.0)?.sqrt()` becomes one
  kernel evaluated in cache-sized blocks: one pass over the data and no
  full-size temporaries. `fused_ops()` reports how many steps a kernel holds.
- **Runs large chunks in parallel.** Kernels, reductions, `lift` and `window`
  split chunks of 65,536 values or more across threads. Set
  `NDSTREAM_THREADS` to override the thread count.
- **Is thread-safe.** `NdStream` is `Send + Sync`.
- **Serves other languages.** The `ffi` module is a C interface; the Python
  package runs its pipelines through it.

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
| `add`, `sub`, `mul`, `div`, `pow`, `minimum`, `maximum` | Fused arithmetic; right side is a stream or `f64` |
| `neg`, `abs`, `sqrt`, `exp`, `ln` | Fused elementwise functions |
| `map`, `zip_with` | Your own elementwise closures, fused with the rest |
| `lift(rank, out_shape, f)` | Map a rank-`rank` cell function over all outer axes |
| `reduce`, `sum`, `mean`, `var`, `std`, `min`, `max`, `index` | Work along one cell axis |
| `window(size, step)` | Sliding windows: moves time into the cell |
| `scan(state_shape, init, f)`, `cumsum()` | Running state along the stream axis |
| `take(n)`, `skip(n)` | Cut the stream axis |
| `collect()`, `frames()`, `chunks()` | Get data out |
| `NdStream::run_many(&[&a, &b])` | Run several streams together; what they share is computed once |

Axis numbers count from the stream axis, so the first cell axis is 1.

## C interface

`cargo build --release` produces a shared library (`libndstream.dylib`, `.so`
or `.dll`) next to the Rust library. A caller builds a pipeline from opaque
handles and pulls chunks from a runner:

```c
h  = nds_source(cell, rank, length, next_chunk, ctx);   // data comes from a callback
h2 = nds_binary_scalar(h, 2.0, /*mul*/ 2, 0);
h3 = nds_reduce(h2, /*axis*/ 1, /*sum*/ 0);
r  = nds_run(h3);
while (nds_next(r, &data, &frames) == 1) { /* use data */ }
```

`nds_run_many` starts several outputs of one pipeline together, which is how
Python runs part of a pipeline here and the rest on NumPy. Functions return null on failure and `nds_last_error()` gives the reason. The
full contract is in the module documentation of `src/ffi.rs`.

## Limits

- `f64` only.
- Fusion covers elementwise operations. Reductions, windows and `lift` each
  end a kernel and make their own pass.
- Threads are started per chunk; there is no persistent pool and no SIMD
  beyond what the compiler vectorizes.
- No operator overloading: arithmetic is by method, because it can fail.
- Shapes are checked at build time, not by the type system.
- A source that yields a frame of the wrong size panics while running.
- No handling of late or out-of-order data, and no alignment by timestamp.

## Tests

```bash
cargo test
```
