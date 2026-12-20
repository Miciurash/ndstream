"""One feature pipeline, run on live Bitcoin trades and on the recording of them.

The pipeline is written once (`features`). This script

1. runs it on Coinbase's public trade feed for BTC, ETH and SOL, printing
   signals as each one-second bar closes and saving every trade it saw;
2. runs the same function again on the saved trades, frame by frame and as
   one stored array, with and without the Rust engine;
3. checks all of those against a separate plain-NumPy implementation.

    pip install websockets
    PYTHONPATH=src python3 examples/live_btc.py --seconds 180 --record trades.jsonl
    PYTHONPATH=src python3 examples/live_btc.py --replay trades.jsonl

Set NDSTREAM_ENGINE to the Rust library to include the engine. The feed is
market data only: no account, no key, and nothing is sent but the subscription.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from datetime import datetime

import numpy as np

import ndstream as nd

FEED = "wss://ws-feed.exchange.coinbase.com"
PRODUCTS = ["BTC-USD", "ETH-USD", "SOL-USD"]
EVERY = 1.0          # seconds per bar
WINDOW = 30          # bars in the rolling window
SIGNALS = ("z-score", "volatility", "volume surge", "vwap gap", "vs BTC")
YEAR = 365 * 24 * 3600


def features(bars):
    """Rolling signals per asset. `bars` has shape (T, assets, 7); see nd.BAR_FIELDS.

    Returns shape (T - WINDOW, 5, assets): for every bar and asset, the
    z-score of the latest return, annualised volatility, volume relative to
    its rolling mean, the close's distance from the bar's VWAP, and the
    z-score relative to Bitcoin's.
    """
    close, volume, vwap = bars[:, :, 3], bars[:, :, 4], bars[:, :, 6]
    pair = nd.log(close).window(2)
    ret = pair[:, 1] - pair[:, 0]                          # one-bar log return
    w = ret.window(WINDOW)
    spread = w.std(axis=1)
    z = (w[:, -1] - w.mean(axis=1)) / (spread + 1e-12)
    vol = spread * math.sqrt(YEAR / EVERY)
    v = volume.skip(1).window(WINDOW)                      # skip(1) lines it up with `ret`
    surge = v[:, -1] / (v.mean(axis=1) + 1e-12)
    gap = ((close - vwap) / close).skip(WINDOW)
    return nd.stack([z, vol, surge, gap, z - z[:, 0]])


def reference(bars: np.ndarray) -> np.ndarray:
    """The same signals written directly in NumPy, for stored data only."""
    view = np.lib.stride_tricks.sliding_window_view
    close, volume, vwap = bars[:, :, 3], bars[:, :, 4], bars[:, :, 6]
    ret = np.diff(np.log(close), axis=0)
    w = view(ret, WINDOW, axis=0)                          # (T - WINDOW, assets, WINDOW)
    spread = w.std(axis=2)
    z = (w[:, :, -1] - w.mean(axis=2)) / (spread + 1e-12)
    v = view(volume[1:], WINDOW, axis=0)
    surge = v[:, :, -1] / (v.mean(axis=2) + 1e-12)
    gap = ((close - vwap) / close)[WINDOW:]
    return np.stack([z, spread * math.sqrt(YEAR / EVERY), surge, gap, z - z[:, :1]], axis=1)


def parse(record: dict) -> tuple[float, int, float, float]:
    when = datetime.fromisoformat(record["time"].replace("Z", "+00:00")).timestamp()
    return when, PRODUCTS.index(record["product_id"]), float(record["price"]), float(record["size"])


def live_trades(seconds: float, record_to: str | None):
    """Trades from the live feed, saved as they arrive."""
    from websockets.sync.client import connect

    out = open(record_to, "w") if record_to else None
    try:
        with connect(FEED, open_timeout=20) as ws:
            ws.send(json.dumps({"type": "subscribe", "product_ids": PRODUCTS, "channels": ["matches"]}))
            stop = time.monotonic() + seconds
            while time.monotonic() < stop:
                try:
                    message = json.loads(ws.recv(timeout=5))
                except TimeoutError:
                    continue
                if message.get("type") != "match":
                    continue
                record = {k: message[k] for k in ("time", "product_id", "price", "size")}
                if out:
                    out.write(json.dumps(record) + "\n")
                yield parse(record)
    finally:
        if out:
            out.close()


def saved_trades(path: str):
    with open(path) as lines:
        for line in lines:
            yield parse(json.loads(line))


def run_stream(trades, on_frame=None):
    """Run `features` frame by frame; return (signals, per-frame seconds, bucketing stats)."""
    stats: dict = {}
    arrived: list[float] = []

    def stamped():
        for frame in nd.bars(trades, every=EVERY, symbols=len(PRODUCTS), stats=stats):
            arrived.append(time.perf_counter())
            yield frame

    frames, took = [], []
    for i, frame in enumerate(features(nd.stream(stamped(), cell_shape=(len(PRODUCTS), 7)))):
        took.append(time.perf_counter() - arrived[i + WINDOW])
        frames.append(frame)
        if on_frame:
            on_frame(i, frame)
    signals = np.stack(frames) if frames else np.empty((0, len(SIGNALS), len(PRODUCTS)))
    return signals, took, stats


def show(i: int, frame: np.ndarray) -> None:
    if i % 10 == 0:
        z, vol, surge, gap, _ = frame[:, 0]
        print(
            f"  bar {i:4d}  BTC z {z:+6.2f}  vol {vol * 100:5.1f}%  volume x{surge:5.2f}  "
            f"vwap gap {gap * 1e4:+5.2f} bp   ETH z {frame[0, 1]:+6.2f}  SOL z {frame[0, 2]:+6.2f}",
            flush=True,
        )


def describe(took: list[float]) -> str:
    if not took:
        return "no frames"
    micro = sorted(t * 1e6 for t in took)
    return (
        f"median {statistics.median(micro):6.0f} us, "
        f"p99 {micro[min(len(micro) - 1, int(len(micro) * 0.99))]:6.0f} us per frame"
    )


def largest_gap(a: np.ndarray, b: np.ndarray) -> str:
    if a.shape != b.shape:
        return f"SHAPES DIFFER {a.shape} vs {b.shape}"
    if np.array_equal(a, b):
        return "identical"
    scale = np.maximum(np.abs(b), 1e-300)
    return f"largest relative difference {np.max(np.abs(a - b) / scale):.1e}"


def main() -> None:
    args = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    args.add_argument("--seconds", type=float, default=180.0, help="how long to follow the live feed")
    args.add_argument("--record", default="trades.jsonl", help="where to save the trades seen live")
    args.add_argument("--replay", help="skip the live run and use this recording")
    options = args.parse_args()

    engine = nd.engine_info()
    plan = nd.explain(features(nd.spec(cell_shape=(len(PRODUCTS), 7))))
    print(f"engine: {'on, ' + str(engine['threads']) + ' threads' if engine else 'off (NumPy only)'}")
    print(f"pipeline: {len(plan.engine_steps)} of {len(plan.engine_steps) + len(plan.backend_steps)} "
          f"steps can run on the engine\n")

    recording = options.replay or options.record
    live = None
    if not options.replay:
        print(f"following {', '.join(PRODUCTS)} on Coinbase for {options.seconds:.0f} s ...")
        live, took, stats = run_stream(live_trades(options.seconds, options.record), show)
        print(f"\nlive: {stats['ticks']} trades -> {stats['bars']} bars -> {len(live)} signal frames "
              f"({stats['late']} late trades dropped)")
        print(f"live compute time: {describe(took)}\n")

    print(f"replaying {recording}")
    again, took, stats = run_stream(saved_trades(recording))
    print(f"replay: {stats['ticks']} trades -> {stats['bars']} bars -> {len(again)} signal frames")
    print(f"replay compute time: {describe(took)}")

    bars = np.stack(list(nd.bars(saved_trades(recording), every=EVERY, symbols=len(PRODUCTS))))
    stored = features(nd.array(bars)).to_numpy()
    plain = reference(bars)

    print("\nsame code, different ways of running it:")
    if live is not None:
        print(f"  live feed        vs replayed frame by frame : {largest_gap(live, again)}")
    print(f"  frame by frame   vs one stored array        : {largest_gap(again, stored)}")
    if engine:
        path = engine["path"]
        nd.use_engine(False)
        numpy_stream, numpy_took, _ = run_stream(saved_trades(recording))
        numpy_stored = features(nd.array(bars)).to_numpy()
        nd.use_engine(path)
        print(f"  engine           vs NumPy, frame by frame   : {largest_gap(again, numpy_stream)}")
        print(f"  engine           vs NumPy, stored array     : {largest_gap(stored, numpy_stored)}")
        print(f"  NumPy-only compute time: {describe(numpy_took)}")
    print(f"  ndstream         vs hand-written NumPy      : {largest_gap(stored, plain)}")

    last = bars[-1]
    print(f"\nlast bar: BTC {last[0, 3]:,.2f}  ETH {last[1, 3]:,.2f}  SOL {last[2, 3]:,.2f}")


if __name__ == "__main__":
    main()
