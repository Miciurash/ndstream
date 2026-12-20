import unittest

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

import ndstream as nd


def zscore(x):
    """Rolling z-score of the newest reading in each 5-step window."""
    w = x.window(5)
    return (w[:, -1] - w.mean(axis=1)) / (w.std(axis=1) + 1e-9)


class BatchLiveParity(unittest.TestCase):
    def test_same_function_on_history_and_live_feed(self):
        rng = np.random.default_rng(0)
        data = rng.normal(size=(50, 3))

        batch = zscore(nd.array(data)).to_numpy()
        live = zscore(nd.stream(iter(data), cell_shape=(3,))).take(46).to_numpy()

        self.assertEqual(batch.shape, (46, 3))
        np.testing.assert_allclose(live, batch)

    def test_shapes_are_reported_before_data_flows(self):
        z = zscore(nd.spec(cell_shape=(3,)))
        self.assertEqual(z.shape, (nd.UNBOUNDED, 3))
        self.assertEqual(repr(z), "NdStream(shape=(∞, 3), dtype=float64)")


class ShapeChecks(unittest.TestCase):
    def test_mismatch_is_raised_when_building_not_when_running(self):
        x = nd.spec(cell_shape=(3,))
        with self.assertRaisesRegex(nd.ShapeError, r"\(3,\) and \(4,\) do not broadcast"):
            x + np.ones(4)

    def test_stream_axes_of_different_length(self):
        with self.assertRaisesRegex(nd.ShapeError, "different lengths"):
            nd.array(np.ones((3, 2))) + nd.array(np.ones((4, 2)))

    def test_axis_out_of_range(self):
        with self.assertRaises(nd.ShapeError):
            nd.array(np.ones((3, 2))).sum(axis=2)

    def test_window_longer_than_history(self):
        with self.assertRaises(nd.ShapeError):
            nd.array(np.ones((3, 2))).window(5)

    def test_wrong_frame_shape_from_a_source(self):
        s = nd.stream(iter([[1.0, 2.0]]), cell_shape=(3,))
        with self.assertRaises(nd.ShapeError):
            s.take(1).to_numpy()


class Unbounded(unittest.TestCase):
    def test_collecting_or_reducing_an_endless_axis_is_refused(self):
        s = nd.spec(cell_shape=(3,))
        with self.assertRaises(nd.UnboundedError):
            s.to_numpy()
        with self.assertRaises(nd.UnboundedError):
            s.sum(axis=0)

    def test_bounded_reduction_over_the_stream_axis_returns_an_array(self):
        total = nd.array(np.arange(6.0).reshape(3, 2)).sum(axis=0)
        np.testing.assert_array_equal(total, [6.0, 9.0])

    def test_take_never_pulls_more_than_asked(self):
        pulled = []

        def source():
            i = 0
            while True:
                pulled.append(i)
                yield float(i)
                i += 1

        out = (nd.stream(source) * 2).take(3).to_numpy()
        np.testing.assert_array_equal(out, [0.0, 2.0, 4.0])
        self.assertEqual(pulled, [0, 1, 2])


class Elementwise(unittest.TestCase):
    def test_constants_broadcast_against_the_cell_not_the_stream_axis(self):
        x = nd.array(np.arange(6.0).reshape(2, 3))
        y = x * np.array([[1.0], [10.0]])  # constant of higher rank than the cell
        self.assertEqual(y.shape, (2, 2, 3))
        np.testing.assert_array_equal(y.to_numpy()[1], [[3, 4, 5], [30, 40, 50]])

    def test_reflected_and_numpy_left_operands(self):
        x = nd.array([1.0, 2.0])
        np.testing.assert_array_equal((10 - x).to_numpy(), [9.0, 8.0])
        np.testing.assert_array_equal((np.float64(10) - x).to_numpy(), [9.0, 8.0])

    def test_two_streams_with_different_chunking_stay_aligned(self):
        data = np.arange(8.0)
        a = nd.array(data)  # one chunk of 8
        b = nd.stream(iter(data), length=8)  # eight chunks of 1
        np.testing.assert_array_equal((a + b).to_numpy(), data * 2)

    def test_one_single_pass_source_can_be_used_twice(self):
        s = nd.stream(iter(np.arange(5.0)))
        np.testing.assert_array_equal((s * s - s).take(5).to_numpy(), [0, 0, 2, 6, 12])

    def test_ufuncs_and_comparisons(self):
        x = nd.array([1.0, 4.0, 9.0])
        np.testing.assert_array_equal(nd.sqrt(x).to_numpy(), [1, 2, 3])
        np.testing.assert_array_equal(nd.where(x > 2, x, 0.0).to_numpy(), [0, 4, 9])


class Lift(unittest.TestCase):
    def test_rank_one_function_maps_over_every_outer_axis(self):
        data = np.random.default_rng(1).normal(size=(6, 4, 3))
        norm = nd.lift(np.linalg.norm, rank=1)
        out = norm(nd.array(data))
        self.assertEqual(out.shape, (6, 4))
        np.testing.assert_allclose(out.to_numpy(), np.linalg.norm(data, axis=-1))

    def test_vectorized_gives_the_same_answer(self):
        data = np.random.default_rng(2).normal(size=(6, 4, 3))
        fast = nd.lift(lambda v: np.linalg.norm(v, axis=-1), rank=1, vectorized=True)
        slow = nd.lift(np.linalg.norm, rank=1)
        np.testing.assert_allclose(
            fast(nd.array(data)).to_numpy(), slow(nd.array(data)).to_numpy()
        )

    def test_two_arguments_with_broadcasting_frames(self):
        a = np.random.default_rng(3).normal(size=(5, 4, 3))
        weights = np.array([1.0, 2.0, 3.0])
        dot = nd.lift(np.dot, rank=(1, 1))
        out = dot(nd.array(a), weights)
        self.assertEqual(out.shape, (5, 4))
        np.testing.assert_allclose(out.to_numpy(), a @ weights)

    def test_output_cells_can_have_their_own_shape(self):
        @nd.lift(rank=1)
        def outer(v):
            return np.outer(v, v)

        out = outer(nd.spec(cell_shape=(2, 3)))
        self.assertEqual(out.shape, (nd.UNBOUNDED, 2, 3, 3))

    def test_cell_cannot_swallow_the_stream_axis(self):
        with self.assertRaisesRegex(nd.ShapeError, r"use \.window"):
            nd.lift(np.linalg.det, rank=2)(nd.spec(cell_shape=(3,)))


class StreamAxis(unittest.TestCase):
    def test_window_matches_numpy_across_chunk_boundaries(self):
        data = np.arange(20.0).reshape(10, 2)
        expect = np.moveaxis(sliding_window_view(data, 4, axis=0), -1, 1)
        for step in (1, 2, 3, 6):
            with self.subTest(step=step):
                batch = nd.array(data).window(4, step)
                live = nd.stream(iter(data), cell_shape=(2,), length=10).window(4, step)
                self.assertEqual(batch.shape, (len(expect[::step]), 4, 2))
                np.testing.assert_array_equal(batch.to_numpy(), expect[::step])
                np.testing.assert_array_equal(live.to_numpy(), expect[::step])

    def test_scan_and_cumsum_carry_state_between_chunks(self):
        data = np.arange(1.0, 7.0).reshape(6, 1)
        live = nd.stream(iter(data), cell_shape=(1,), length=6)
        np.testing.assert_array_equal(live.cumsum().to_numpy(), np.cumsum(data, axis=0))

        ema = nd.array(data).scan(lambda s, x: 0.5 * s + 0.5 * x, np.zeros(1))
        self.assertEqual(ema.shape, (6, 1))
        self.assertAlmostEqual(float(ema.to_numpy()[-1, 0]), 5.015625)

    def test_skip_and_take(self):
        x = nd.array(np.arange(10.0))
        np.testing.assert_array_equal(x.skip(7).to_numpy(), [7, 8, 9])
        self.assertEqual(x.skip(7).take(2).shape, (2,))

    def test_first_index_must_be_the_whole_stream_axis(self):
        with self.assertRaises(IndexError):
            nd.array(np.ones((3, 2)))[0]


if __name__ == "__main__":
    unittest.main()
