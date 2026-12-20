"""Time the same pipelines on NumPy and on the Rust engine.

    cargo build --release            (in ndstream-rs)
    PYTHONPATH=src python3 examples/bench.py ../ndstream-rs/target/release/libndstream.dylib
"""

import sys
import time

import numpy as np

import ndstream as nd


def zscore(x):
    w = x.window(5)
    return (w[:, -1] - w.mean(axis=1)) / (w.std(axis=1) + 1e-9)


def chain(x):
    return nd.sqrt(abs(x * 1.5 + 0.25)) * (x - 1) / (x * x + 1) + nd.exp(-abs(x))


def reduce_rows(x):
    return (x * x).sum(axis=1) - x.mean(axis=1) * x.max(axis=1)


def clipped(x):
    """Mixed: `where` and the comparison run on NumPy, the rest on the engine."""
    y = nd.sqrt(abs(x * 1.5 + 0.25)) * (x - 1) / (x * x + 1)
    kept = nd.where(y > 0, y, 0.0)
    return (kept * kept + nd.exp(-kept)).sum(axis=1) / (kept.max(axis=1) + 1.0)


def ranked(x):
    """Mixed: a Python function lifted over rows sits between two engine stretches."""
    y = nd.sqrt(abs(x * 1.5 + 0.25)) * (x - 1) / (x * x + 1)
    order = nd.lift(lambda row: np.sort(row), rank=1)(y)
    return (order * order + nd.exp(-abs(order))).mean(axis=1)


def one_step(x):
    return x * 2.0


def best(fn, repeats=5):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return min(times)


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    library = sys.argv[1]
    rng = np.random.default_rng(0)
    cases = [
        ("elementwise chain, 4M x 8", chain, rng.normal(size=(4_000_000, 8))),
        ("row reductions, 4M x 8", reduce_rows, rng.normal(size=(4_000_000, 8))),
        ("rolling z-score, 1M x 8", zscore, rng.normal(size=(1_000_000, 8))),
        ("rolling z-score, live, 20k frames x 8", zscore, rng.normal(size=(20_000, 8))),
        ("mixed: where between chains, 4M x 8", clipped, rng.normal(size=(4_000_000, 8))),
        ("mixed: lifted sort between chains, 200k x 8", ranked, rng.normal(size=(200_000, 8))),
        ("mixed: same, live, 20k frames x 8", ranked, rng.normal(size=(20_000, 8))),
        ("one step only, 4M x 8 (min_steps=1)", one_step, rng.normal(size=(4_000_000, 8))),
    ]
    nd.use_engine(library)
    print(f"engine threads: {nd.engine_info()['threads']}\n")
    nd.use_engine(False)
    print(f"{'pipeline':46} {'numpy':>9} {'engine':>9} {'speedup':>8}  steps on engine")
    for name, fn, data in cases:
        if "live" in name:
            frames = list(data)
            n = len(frames) - 4 if fn is zscore else len(frames)

            def run():
                return fn(nd.stream(iter(frames), cell_shape=(8,))).take(n).to_numpy()
        else:

            def run():
                return fn(nd.array(data)).to_numpy()

        nd.use_engine(False)
        expect = run()
        slow = best(run)
        nd.use_engine(library, min_steps=1 if fn is one_step else 2)
        np.testing.assert_allclose(run(), expect, rtol=1e-9, atol=1e-9)
        fast = best(run)
        report = nd.explain(fn(nd.spec(cell_shape=(8,))))
        share = f"{len(report.engine_steps)} of {len(report.engine_steps) + len(report.backend_steps)}"
        print(f"{name:46} {slow * 1e3:7.0f}ms {fast * 1e3:7.0f}ms {slow / fast:7.1f}x  {share}")
    nd.use_engine(False, min_steps=2)


if __name__ == "__main__":
    main()
