"""Turn irregular, timestamped events into frames at a fixed interval.

A stream has one frame per tick of its stream axis, but real feeds deliver
events at irregular times. ``bars`` buckets them by the time carried in each
event, never by the clock, so a recording replays to exactly the same frames
as the live feed produced.
"""

from __future__ import annotations

import math
from typing import Iterable, Iterator

import numpy as np

__all__ = ["bars", "BAR_FIELDS"]

#: The values in each bar, in order along the last axis.
BAR_FIELDS = ("open", "high", "low", "close", "volume", "trades", "vwap")


def bars(
    ticks: Iterable[tuple[float, int, float, float]],
    every: float = 1.0,
    symbols: int = 1,
    stats: dict | None = None,
) -> Iterator[np.ndarray]:
    """Bucket trades into bars of ``every`` seconds; yield one frame per bar.

    ``ticks`` yields ``(time_in_seconds, symbol_index, price, size)``. Each
    frame has shape ``(symbols, 7)`` holding ``BAR_FIELDS`` for every symbol.

    - Bars start once every symbol has traded, so no frame has a missing price.
    - A bar is emitted when the first trade of a later bar arrives. The bar in
      progress when ``ticks`` ends is not emitted.
    - A symbol with no trades in a bar repeats its last price with volume 0.
    - A trade older than the bar in progress is dropped and counted in
      ``stats["late"]``; ``stats["ticks"]`` and ``stats["bars"]`` count the rest.

    Feed the result to ``nd.stream(bars(...), cell_shape=(symbols, 7))``.
    """
    if every <= 0:
        raise ValueError("every must be positive")
    if symbols < 1:
        raise ValueError("symbols must be at least 1")
    counts = stats if stats is not None else {}
    counts.update(ticks=0, late=0, bars=0)

    last = np.full(symbols, np.nan)          # last traded price per symbol
    seen = 0
    current: int | None = None               # index of the bar in progress
    first = np.empty(symbols)
    high = np.empty(symbols)
    low = np.empty(symbols)
    volume = np.empty(symbols)
    trades = np.empty(symbols)
    notional = np.empty(symbols)

    def reset() -> None:
        first[:] = np.nan
        high[:] = -np.inf
        low[:] = np.inf
        volume[:] = 0.0
        trades[:] = 0.0
        notional[:] = 0.0

    def flush() -> np.ndarray:
        quiet = trades == 0
        frame = np.empty((symbols, 7))
        frame[:, 0] = np.where(quiet, last, first)
        frame[:, 1] = np.where(quiet, last, high)
        frame[:, 2] = np.where(quiet, last, low)
        frame[:, 3] = last
        frame[:, 4] = volume
        frame[:, 5] = trades
        frame[:, 6] = np.where(quiet, last, notional / np.where(quiet, 1.0, volume))
        return frame

    for time, symbol, price, size in ticks:
        counts["ticks"] += 1
        bucket = math.floor(time / every)
        if current is None:
            if math.isnan(last[symbol]):
                seen += 1
            last[symbol] = price
            if seen == symbols:
                current = bucket + 1
                reset()
            continue
        if bucket < current:
            if counts["bars"] == 0:
                last[symbol] = price          # still before the first bar
            else:
                counts["late"] += 1
            continue
        while bucket > current:
            yield flush()
            counts["bars"] += 1
            current += 1
            reset()
        if trades[symbol] == 0:
            first[symbol] = price
        high[symbol] = max(high[symbol], price)
        low[symbol] = min(low[symbol], price)
        volume[symbol] += size
        trades[symbol] += 1
        notional[symbol] += price * size
        last[symbol] = price
