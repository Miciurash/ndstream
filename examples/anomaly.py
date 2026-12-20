"""One function, run on stored history and on a live feed.

    PYTHONPATH=src python3 examples/anomaly.py
"""

import numpy as np

import ndstream as nd


def zscore(x):
    """How unusual is the newest reading, compared with the last 5?"""
    w = x.window(5)  # (T, sensors) -> (T', 5, sensors)
    return (w[:, -1] - w.mean(axis=1)) / (w.std(axis=1) + 1e-9)


def sensor_feed(rng):
    """Pretend live source: three sensors, one reading at a time, forever."""
    while True:
        yield rng.normal(size=3)


# 1. Check the pipeline before any data exists.
print("pipeline shape:", zscore(nd.spec(cell_shape=(3,))))

# 2. Stored history: one NumPy array in, one NumPy array out.
history = np.random.default_rng(0).normal(size=(1000, 3))
print("history:", zscore(nd.array(history)).to_numpy().shape)

# 3. Live feed: same function, frames arrive one by one.
live = zscore(nd.stream(sensor_feed(np.random.default_rng(1)), cell_shape=(3,)))
for i, frame in enumerate(live.take(3)):
    print(f"live frame {i}:", np.round(frame, 2))

# 4. A shape bug is rejected when the expression is built.
try:
    zscore(nd.spec(cell_shape=(3,))) * np.ones(4)
except nd.ShapeError as err:
    print("caught before running:", err)
