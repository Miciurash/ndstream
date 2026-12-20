"""The same behaviour, with pipelines running on the Rust engine.

Skipped unless the engine library is built. It is looked for at
``NDSTREAM_ENGINE``, then at ``../ndstream-rs/target/release``.
"""

import os
import pathlib
import sys
import unittest
import warnings

import numpy as np

import ndstream as nd
from ndstream import _engine

import test_ndstream as base


def _library() -> str | None:
    named = os.environ.get("NDSTREAM_ENGINE")
    if named:
        return named
    ext = {"darwin": "dylib", "win32": "dll"}.get(sys.platform, "so")
    prefix = "" if sys.platform == "win32" else "lib"
    guess = (
        pathlib.Path(__file__).resolve().parents[2]
        / "ndstream-rs"
        / "target"
        / "release"
        / f"{prefix}ndstream.{ext}"
    )
    return str(guess) if guess.exists() else None


def setUpModule():
    path = _library()
    if path is None:
        raise unittest.SkipTest("engine library not built (cargo build --release in ndstream-rs)")
    nd.use_engine(path)


def tearDownModule():
    nd.use_engine(False)


# Every behaviour test again, this time with the engine switched on.
class BatchLiveParity(base.BatchLiveParity):
    pass


class ShapeChecks(base.ShapeChecks):
    pass


class Unbounded(base.Unbounded):
    pass


class Elementwise(base.Elementwise):
    pass


class Lift(base.Lift):
    pass


class StreamAxis(base.StreamAxis):
    pass


class Engine(unittest.TestCase):
    def runs(self, fn):
        before = _engine.stats["runs"]
        result = fn()
        return result, _engine.stats["runs"] - before

    def test_engine_reports_itself(self):
        info = nd.engine_info()
        self.assertTrue(os.path.exists(info["path"]))
        self.assertGreaterEqual(info["threads"], 1)

    def test_supported_pipelines_run_on_the_engine(self):
        data = np.random.default_rng(0).normal(size=(200, 3))
        z = base.zscore(nd.array(data))
        out, runs = self.runs(z.to_numpy)
        self.assertEqual(runs, 1)

        nd.use_engine(False)
        try:
            expect = base.zscore(nd.array(data)).to_numpy()
        finally:
            nd.use_engine(_library())
        np.testing.assert_allclose(out, expect, rtol=1e-12, atol=1e-12)

    def test_elementwise_chains_are_fused(self):
        x = nd.spec(cell_shape=(3,))
        y = nd.sqrt(abs(-(x * 2 + 1) / 3)) ** 2
        self.assertEqual(_engine.fused_ops(y), 7)

    def test_unsupported_operations_fall_back_to_numpy(self):
        data = np.random.default_rng(1).normal(size=(6, 4, 3))
        norm = nd.lift(np.linalg.norm, rank=1)(nd.array(data) * 2)
        out, runs = self.runs(norm.to_numpy)
        self.assertEqual(runs, 0)
        np.testing.assert_allclose(out, np.linalg.norm(data * 2, axis=-1))

        # Slices inside a frame are not an engine operation.
        sliced, runs = self.runs((nd.array(data)[:, 1:3, 0] + 1).to_numpy)
        self.assertEqual(runs, 0)
        np.testing.assert_allclose(sliced, data[:, 1:3, 0] + 1)

        # Integer data keeps integer semantics, so it stays off the engine.
        ints, runs = self.runs((nd.array(np.arange(6)) // 4).to_numpy)
        self.assertEqual(runs, 0)
        self.assertEqual(ints.dtype.kind, "i")
        np.testing.assert_array_equal(ints, [0, 0, 0, 0, 1, 1])

    def test_every_engine_operation_matches_numpy(self):
        rng = np.random.default_rng(2)
        a = rng.normal(size=(64, 4, 3))
        b = rng.uniform(0.5, 2.0, size=(64, 4, 3))
        row = rng.normal(size=(64, 3))
        cases = {
            "arithmetic": lambda x, y, r: (x + y) * 2 - y / x + 1 / y - (3 - x) ** 2,
            "powers": lambda x, y, r: y ** x + y ** 0.5 + 2.0 ** x,
            "functions": lambda x, y, r: nd.sqrt(y) + nd.exp(x) - nd.log(y) + abs(x) + -x,
            "min/max": lambda x, y, r: nd.minimum(x, y) + nd.maximum(x, 0.25),
            "broadcast": lambda x, y, r: x * r + r,
            "reduce": lambda x, y, r: x.sum(axis=2) + x.mean(axis=-1) - x.std(axis=2)
            + x.var(axis=2) + x.min(axis=2) * x.max(axis=2),
            "outer axis": lambda x, y, r: x.sum(axis=1) + r,
            "index": lambda x, y, r: x[:, 1] + x[:, -1] - x[:, :, 2].sum(axis=1) + r,
            "window": lambda x, y, r: r.window(5, 2).mean(axis=1) - r.window(5, 2)[:, -1],
            "cut": lambda x, y, r: r.skip(7).take(20).cumsum(),
        }
        for name, expr in cases.items():
            with self.subTest(name):
                args = (nd.array(a), nd.array(b), nd.array(row))
                nd.use_engine(False)
                try:
                    expect = expr(*args).to_numpy()
                finally:
                    nd.use_engine(_library())
                got, runs = self.runs(expr(*args).to_numpy)
                np.testing.assert_allclose(got, expect, rtol=1e-12, atol=1e-12)
                self.assertEqual(runs, 1, "expected this pipeline to run on the engine")

    def test_nan_handling_matches_numpy(self):
        x = nd.array(np.array([[1.0, np.nan, 3.0], [4.0, 5.0, 6.0]]))
        self.assertTrue(np.isnan(x.min(axis=1).to_numpy()[0]))
        self.assertEqual(x.max(axis=1).to_numpy()[1], 6.0)
        self.assertTrue(np.isnan(nd.maximum(x, 2.0).to_numpy()[0, 1]))

    def test_large_inputs_cross_the_parallel_threshold(self):
        data = np.random.default_rng(3).normal(size=(60_000, 8))
        got, runs = self.runs(lambda: ((nd.array(data) * 3 + 1).sum(axis=1)).to_numpy())
        self.assertEqual(runs, 1)
        np.testing.assert_allclose(got, (data * 3 + 1).sum(axis=1), rtol=1e-12)

    def test_a_failing_source_raises_the_original_error(self):
        def frames():
            yield [1.0, 2.0, 3.0]
            raise KeyError("sensor went away")

        s = nd.stream(frames, cell_shape=(3,)) * 2
        with self.assertRaisesRegex(KeyError, "sensor went away"):
            s.take(5).to_numpy()


if __name__ == "__main__":
    unittest.main()


def _both(build):
    """Run a pipeline on NumPy and with the engine; return both results and engine sessions."""
    path = nd.engine_info()["path"]
    nd.use_engine(False)
    expect = build().to_numpy()
    nd.use_engine(path)
    before = _engine.stats["runs"]
    got = build().to_numpy()
    return expect, got, _engine.stats["runs"] - before


class Mixed(unittest.TestCase):
    """Pipelines where only some steps are engine operations."""

    def setUp(self):
        self.data = np.random.default_rng(3).normal(size=(200, 4, 3))

    def test_a_lift_in_the_middle_keeps_both_sides_on_the_engine(self):
        def build():
            x = nd.array(self.data)
            before = nd.sqrt(abs(x * 2.0 + 1.0))                     # engine
            mid = nd.lift(lambda v: v / np.linalg.norm(v), rank=1)(before)   # NumPy
            return (mid * 3.0 - 1.0).sum(axis=2)                     # engine

        expect, got, sessions = _both(build)
        np.testing.assert_allclose(got, expect, rtol=1e-12)
        self.assertEqual(sessions, 2)
        report = nd.explain(build())
        self.assertEqual(report.mode, "mixed")
        self.assertEqual(report.stretches, 2)
        self.assertEqual(len(report.backend_steps), 1)
        self.assertIn("lift", report.backend_steps[0][0])

    def test_engine_and_backend_can_feed_each_other_within_one_stretch(self):
        # `o` is an engine output read by a NumPy step whose result returns to
        # the same engine stretch.
        def build():
            x = nd.array(self.data)
            o = x * 2.0 + 1.0
            return o + nd.lift(lambda v: np.cumsum(v), rank=1)(o) * 0.5

        expect, got, sessions = _both(build)
        np.testing.assert_allclose(got, expect, rtol=1e-12)
        self.assertEqual(sessions, 1)

    def test_a_single_pass_source_is_read_once_by_engine_and_backend(self):
        frames = list(self.data[:, 0])
        pulled = []

        def feed():
            for f in frames:
                pulled.append(1)
                yield f

        def build():
            pulled.clear()
            x = nd.stream(feed(), cell_shape=(3,))
            fast = (x * 2.0 + 1.0).window(4).mean(axis=1)      # engine
            slow = nd.where(x > 0, x, 0.0).window(4)[:, -1]    # NumPy
            return (fast - slow).take(len(frames) - 3)

        expect, got, sessions = _both(build)
        np.testing.assert_allclose(got, expect, rtol=1e-12)
        self.assertGreaterEqual(sessions, 1)
        self.assertEqual(len(pulled), len(frames))

    def test_live_frames_come_out_one_at_a_time(self):
        seen = []

        def feed():
            for i in range(50):
                seen.append(i)
                yield np.full(3, float(i))

        x = nd.stream(feed(), cell_shape=(3,))
        y = nd.lift(lambda v: v[::-1], rank=1)(x * 2.0 + 1.0) * 0.5 + 1.0
        it = iter(y)
        first = next(it)
        np.testing.assert_allclose(first, [1.5, 1.5, 1.5])
        self.assertLessEqual(len(seen), 2)   # no read-ahead through the engine

    def test_short_stretches_stay_on_the_backend(self):
        x = nd.array(self.data)
        one_step = nd.lift(lambda v: v * 1.0, rank=1)(x) * 2.0
        report = nd.explain(one_step)
        self.assertEqual(report.mode, "backend")
        self.assertIn("too few", report.backend_steps[-1][1])
        before = _engine.stats["runs"]
        one_step.to_numpy()
        self.assertEqual(_engine.stats["runs"], before)

        path = nd.engine_info()["path"]
        try:
            nd.use_engine(path, min_steps=1)
            self.assertEqual(nd.explain(one_step).mode, "mixed")
            np.testing.assert_allclose(one_step.to_numpy(), self.data * 2.0)
        finally:
            nd.use_engine(path, min_steps=2)

    def test_non_float64_steps_run_on_the_backend_and_say_why(self):
        ints = nd.array(np.arange(12).reshape(4, 3))
        report = nd.explain((ints * 2 + 1).sum(axis=1))
        self.assertEqual(report.mode, "backend")
        self.assertTrue(all("float64" in why for _, why in report.backend_steps))

    def test_explain_gives_reasons_and_reads_well(self):
        x = nd.array(self.data)
        y = ((x * 2.0 + 1.0)[:, 1:3] + np.ones(3)).sum(axis=(1, 2))
        report = nd.explain(y)
        reasons = " | ".join(why for _, why in report.backend_steps)
        self.assertIn("single position", reasons)
        self.assertIn("array constant", reasons)
        self.assertIn("more than one axis", reasons)
        text = str(report)
        self.assertIn("2 of 5 steps on the engine", text)
        self.assertIn("backend  getitem", text)

        whole = nd.explain((x * 2.0 + 1.0).sum(axis=1))
        self.assertEqual((whole.mode, whole.backend_steps), ("engine", []))

    def test_explain_works_without_the_engine(self):
        path = nd.engine_info()["path"]
        y = (nd.array(self.data) * 2.0 + 1.0).sum(axis=1)
        try:
            nd.use_engine(False)
            report = nd.explain(y)
            self.assertFalse(report.engine_loaded)
            self.assertEqual(report.mode, "engine")
            self.assertIn("not loaded", str(report))
        finally:
            nd.use_engine(path)

    def test_fallback_warning_is_opt_in(self):
        path = nd.engine_info()["path"]
        x = nd.array(self.data)
        mixed = nd.lift(lambda v: v * 1.0, rank=1)(x * 2.0 + 1.0)
        pure = (x * 2.0 + 1.0).sum(axis=1)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            mixed.to_numpy()                        # silent by default
        try:
            nd.use_engine(path, warn=True)
            with self.assertWarns(nd.EngineFallbackWarning) as caught:
                mixed.to_numpy()
            self.assertIn("lift", str(caught.warning))
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                pure.to_numpy()                     # nothing fell back, nothing to say
        finally:
            nd.use_engine(path, warn=False)

    def test_errors_in_backend_steps_between_engine_stretches_surface(self):
        def boom(v):
            if v[0] > 1e6:
                raise KeyError("bad cell")
            return v

        x = nd.array(np.concatenate([np.ones((5, 3)), np.full((1, 3), 1e9)]))
        y = (nd.lift(boom, rank=1, out_shape=(3,), out_dtype=np.float64)(x * 2.0 + 1.0) * 2.0 + 1.0)
        with self.assertRaises(KeyError):
            y.to_numpy()
