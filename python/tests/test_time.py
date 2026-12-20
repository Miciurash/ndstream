"""Time bucketing and stacking."""

import unittest

import numpy as np

import ndstream as nd


class Bars(unittest.TestCase):
    def test_trades_become_bars_with_gaps_filled(self):
        ticks = [
            (10.2, 0, 100.0, 1.0),      # before the first bar: sets the starting price
            (11.1, 0, 101.0, 2.0),
            (11.6, 0, 99.0, 1.0),
            (11.9, 0, 100.0, 1.0),
            (14.5, 0, 105.0, 3.0),      # bars 12 and 13 are empty
            (15.0, 0, 106.0, 1.0),      # closes bar 14; bar 15 is never emitted
        ]
        stats = {}
        frames = list(nd.bars(ticks, every=1.0, stats=stats))
        self.assertEqual(len(frames), 4)
        self.assertEqual(frames[0].shape, (1, 7))
        o, h, l, c, v, n, vwap = frames[0][0]
        self.assertEqual((o, h, l, c, v, n), (101.0, 101.0, 99.0, 100.0, 4.0, 3.0))
        self.assertAlmostEqual(vwap, (101 * 2 + 99 + 100) / 4)
        for quiet in frames[1:3]:
            np.testing.assert_array_equal(quiet[0], [100, 100, 100, 100, 0, 0, 100])
        np.testing.assert_array_equal(frames[3][0], [105, 105, 105, 105, 3, 1, 105])
        self.assertEqual(stats, {"ticks": 6, "late": 0, "bars": 4})

    def test_bars_wait_for_every_symbol_and_drop_late_trades(self):
        ticks = [
            (1.0, 0, 10.0, 1.0),
            (2.0, 0, 11.0, 1.0),
            (2.5, 1, 50.0, 1.0),        # both symbols seen: bars start at 3
            (3.2, 1, 51.0, 2.0),
            (4.1, 0, 12.0, 1.0),
            (3.9, 1, 99.0, 9.0),        # late: bar 3 is already out
            (5.0, 0, 13.0, 1.0),
        ]
        stats = {}
        frames = list(nd.bars(ticks, symbols=2, stats=stats))
        self.assertEqual(len(frames), 2)
        np.testing.assert_array_equal(frames[0][:, 3], [11.0, 51.0])   # closes
        np.testing.assert_array_equal(frames[0][:, 4], [0.0, 2.0])     # volumes
        np.testing.assert_array_equal(frames[1][:, 3], [12.0, 51.0])
        self.assertEqual(stats["late"], 1)

    def test_bars_feed_a_stream(self):
        ticks = [(t / 4, 0, 100.0 + t, 1.0) for t in range(40)]
        x = nd.stream(nd.bars(ticks, every=1.0), cell_shape=(1, 7))
        closes = x[:, 0, 3].take(5).to_numpy()
        np.testing.assert_array_equal(closes, [107.0, 111.0, 115.0, 119.0, 123.0])


class Stack(unittest.TestCase):
    def test_stack_adds_a_cell_axis(self):
        data = np.arange(24.0).reshape(4, 2, 3)
        x = nd.array(data)
        y = nd.stack([x.sum(axis=1), x.mean(axis=1), x[:, 0]])
        self.assertEqual(y.shape, (4, 3, 3))
        expect = np.stack([data.sum(1), data.mean(1), data[:, 0]], axis=1)
        np.testing.assert_array_equal(y.to_numpy(), expect)

    def test_stack_reads_a_live_source_once(self):
        pulled = []

        def feed():
            for i in range(6):
                pulled.append(i)
                yield np.full(2, float(i))

        x = nd.stream(feed(), cell_shape=(2,))
        y = nd.stack([x * 2.0, x + 1.0]).take(6).to_numpy()
        self.assertEqual(y.shape, (6, 2, 2))
        self.assertEqual(len(pulled), 6)

    def test_stack_checks_shapes(self):
        with self.assertRaises(nd.ShapeError):
            nd.stack([nd.spec(cell_shape=(2,)), nd.spec(cell_shape=(3,))])
        with self.assertRaises(nd.ShapeError):
            nd.stack([nd.array(np.ones((3, 2))), nd.array(np.ones((4, 2)))])
        with self.assertRaises(TypeError):
            nd.stack([])


if __name__ == "__main__":
    unittest.main()
