# ndstream

N-dimensional arrays whose first axis may never end. Treat every value as a
multi-dimensional stream, and let operations lift over the dimensions
automatically: write numeric logic once, run it on stored history or on a live
feed, and catch shape errors before any data flows.

Status: an experiment, not a product. Nothing here is published to PyPI,
crates.io or npm, and there are no plans to maintain it.

## Packages

| Folder | What it is | Version |
|---|---|---|
| [`python/`](python) | Library over NumPy, JAX or any array-API backend; can run on the Rust engine | 0.4.0 |
| [`rust/`](rust) | The engine: fuses elementwise chains, runs large chunks in parallel, exposes a C interface | 0.3.0 |
| [`typescript/`](typescript) | The same model with cell shapes checked by the type system, plus RxJS and store bridges | 0.2.0 |

The three share one model: a stream has shape `(T, ...cell)`, axis 0 is time
and may be unbounded, and the remaining axes are the shape of one frame. Each
package's README covers its API and limits.

## Running the tests

```bash
cd rust && cargo test && cargo build --release
```

```bash
cd python && PYTHONPATH=src python3 -m unittest discover -s tests
```

```bash
cd typescript && bun install && bun test && bun run typecheck
```

The Python engine tests find the Rust library at `rust/target/release` and are
skipped if it is not built. The JAX and `array_api_strict` tests are skipped
unless those packages are installed.

## Where the idea comes from

The model follows ShapeRank's "every value is a multi-dimensional stream" and
APL-style rank polymorphism. No ShapeRank code is used.

## What was measured

- The Rust engine ran Python pipelines 3.4 to 3.9 times faster than NumPy on
  a 10-core laptop when every step was an engine operation, and gave no gain
  when a Python-level `lift` dominated the pipeline.
- One feature function run on a live Coinbase trade feed and on the recording
  of it produced bit-identical results (`python/examples/live_btc.py`).

Neither result shows that anyone needs this. The parity comes from bucketing
by event time and deterministic maths, which a plain loop also gives, and late
or out-of-order data is not handled.

## License

Apache-2.0. See [LICENSE](LICENSE).
