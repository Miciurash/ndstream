"""ndstream on array libraries other than NumPy.

`array_api_strict` implements the Python array API standard and nothing more,
so passing here means ndstream relies only on the standard. JAX is the backend
people are most likely to use. Each class is skipped if its library is missing.
"""

import unittest

import numpy as np

import ndstream as nd

try:
    import array_api_strict as strict
except ImportError:  # pragma: no cover
    strict = None

try:
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
except ImportError:  # pragma: no cover
    jax = jnp = None


def zscore(x):
    w = x.window(5)
    return (w[:, -1] - w.mean(axis=1)) / (w.std(axis=1) + 1e-9)


def to_numpy(a):
    try:
        return np.asarray(a)
    except Exception:
        return np.from_dlpack(a)


class BackendContract:
    """Run with ``self.xp`` set to an array namespace."""

    xp = None

    def setUp(self):
        self.data = np.random.default_rng(0).normal(size=(40, 3))
        self.expect = zscore(nd.array(self.data)).to_numpy()

    def native(self, a):
        return self.xp.asarray(a)

    def assert_native(self, a):
        self.assertIs(a.__array_namespace__(), nd.array(self.native([0.0])).xp)
        self.assertNotIsInstance(a, np.ndarray)

    def test_stored_data_stays_in_its_library(self):
        z = zscore(nd.array(self.native(self.data)))
        self.assertEqual(z.shape, (36, 3))
        out = z.collect()
        self.assert_native(out)
        np.testing.assert_allclose(to_numpy(out), self.expect, rtol=1e-9, atol=1e-9)

    def test_live_feed_matches_stored_data(self):
        live = zscore(nd.stream(iter(self.data.tolist()), cell_shape=(3,), xp=self.xp))
        out = live.take(36).collect()
        self.assert_native(out)
        np.testing.assert_allclose(to_numpy(out), self.expect, rtol=1e-9, atol=1e-9)

    def test_shape_errors_are_still_raised_when_building(self):
        x = nd.spec(cell_shape=(3,), xp=self.xp)
        self.assertEqual(zscore(x).shape, (nd.UNBOUNDED, 3))
        with self.assertRaises(nd.ShapeError):
            x + self.native(np.ones(4))

    def test_elementwise_functions_and_constants(self):
        x = nd.array(self.native(np.array([[1.0, 4.0], [9.0, 16.0]])))
        out = nd.sqrt(x) * 2 + self.native(np.array([10.0, 20.0])) - 1
        np.testing.assert_allclose(to_numpy(out.collect()), [[11, 23], [15, 27]])
        picked = nd.where(x > 5, x, -x)
        np.testing.assert_allclose(to_numpy(picked.collect()), [[-1, -4], [9, 16]])
        np.testing.assert_allclose(to_numpy(nd.maximum(x, 5.0).collect()), [[5, 5], [9, 16]])

    def test_lift_runs_user_functions_on_native_cells(self):
        xp = self.xp
        data = np.random.default_rng(1).normal(size=(5, 4, 3))
        seen = []

        def norm(v):
            seen.append(v)
            return xp.sqrt(xp.sum(v * v))

        out = nd.lift(norm, rank=1)(nd.array(self.native(data)))
        self.assertEqual(out.shape, (5, 4))
        np.testing.assert_allclose(to_numpy(out.collect()), np.linalg.norm(data, axis=-1))
        self.assert_native(seen[-1])

        fast = nd.lift(lambda v: xp.sum(v, axis=-1), rank=1, vectorized=True)
        np.testing.assert_allclose(
            to_numpy(fast(nd.array(self.native(data))).collect()), data.sum(axis=-1)
        )

    def test_running_state_and_cuts(self):
        data = np.arange(1.0, 9.0).reshape(8, 1)
        x = nd.stream(iter(data.tolist()), cell_shape=(1,), length=8, xp=self.xp)
        np.testing.assert_allclose(to_numpy(x.cumsum().collect()), np.cumsum(data, axis=0))

        y = nd.array(self.native(data))
        ema = y.scan(lambda s, f: 0.5 * s + 0.5 * f, self.native(np.zeros(1)))
        self.assertAlmostEqual(float(to_numpy(ema.collect())[-1, 0]), 7.00390625)
        np.testing.assert_allclose(to_numpy(y.skip(5).take(2).collect()), [[6.0], [7.0]])
        np.testing.assert_allclose(to_numpy(y.window(3, 2).sum(axis=1).collect())[:, 0], [6, 12, 18])

    def test_two_libraries_do_not_mix_silently(self):
        with self.assertRaises((TypeError, nd.ShapeError)):
            nd.array(self.native(np.ones((2, 3)))) + nd.array(np.ones((2, 3)))


@unittest.skipIf(strict is None, "array_api_strict is not installed")
class StrictArrayApi(BackendContract, unittest.TestCase):
    xp = strict


@unittest.skipIf(jnp is None, "jax is not installed")
class Jax(BackendContract, unittest.TestCase):
    xp = jnp

    def test_results_are_jax_arrays(self):
        out = zscore(nd.array(jnp.asarray(self.data))).collect()
        self.assertIsInstance(out, jax.Array)

    def test_a_pipeline_can_be_differentiated(self):
        # Because chunks stay JAX arrays, JAX can trace straight through.
        def loss(scale):
            x = nd.array(jnp.asarray(self.data)) * scale
            return jnp.sum(x.sum(axis=1).collect())

        grad = jax.grad(loss)(2.0)
        self.assertAlmostEqual(float(grad), float(self.data.sum()), places=9)


if __name__ == "__main__":
    unittest.main()
