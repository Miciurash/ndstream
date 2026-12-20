import { describe, expect, test } from "bun:test";

import { from, map, Subject, take, toArray, firstValueFrom } from "rxjs";

import { NdStream, ShapeError, UnboundedError } from "../src/index";

/** Deterministic pseudo-random values in [-1, 1). */
function noise(n: number): number[] {
  let state = 0x2545f491;
  return Array.from({ length: n }, () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return (state / 2 ** 32) * 2 - 1;
  });
}

const rows = (data: number[], width: number): number[][] =>
  Array.from({ length: data.length / width }, (_, i) => data.slice(i * width, (i + 1) * width));

/** Rolling z-score of the newest reading in each 5-step window. */
function zscore(x: NdStream<[3]>): NdStream<[3]> {
  const w = x.window(5);
  return w.index(1, 4).sub(w.mean(1)).div(w.std(1).add(1e-9));
}

describe("batch and live parity", () => {
  test("the same function runs on history and on a live feed", async () => {
    const data = noise(50 * 3);

    const batch = await zscore(NdStream.fromArray(data, [3])).toArray();
    expect(batch.shape).toEqual([46, 3]);

    async function* feed() {
      for (const row of rows(data, 3)) yield row;
    }
    const live = await zscore(NdStream.from(feed(), [3])).take(46).toArray();
    expect(live.shape).toEqual([46, 3]);
    expect([...live.data]).toEqual([...batch.data]);
  });

  test("shapes are known before data flows", () => {
    const z = zscore(NdStream.spec([3]));
    expect(z.toString()).toBe("NdStream(∞, 3)");
    expect(z.shape).toEqual([Infinity, 3]);
    expect(z.bounded).toBe(false);
  });
});

describe("shape checks at build time", () => {
  // Shapes typed as number[] skip the compile-time check, so these exercise
  // the runtime check that backs it up.
  const loose = (cell: number[]): NdStream => NdStream.spec(cell);

  test("mismatches throw when the expression is built", () => {
    expect(() => loose([3]).add(loose([4]))).toThrow(ShapeError);
    expect(() => loose([3]).add(loose([4]))).toThrow("do not broadcast");
    const x: NdStream = NdStream.fromArray(new Array(6).fill(0), [2]);
    const y: NdStream = NdStream.fromArray(new Array(8).fill(0), [2]);
    expect(() => x.add(y)).toThrow("different lengths");
    expect(() => x.sum(2 as number)).toThrow(ShapeError);
    expect(() => x.window(5)).toThrow(ShapeError);
    expect(() => x.index(1 as number, 2)).toThrow(ShapeError);
    expect(() => NdStream.fromArray([1, 2, 3, 4, 5], [2])).toThrow(ShapeError);
    expect(() => loose([3]).lift(2 as number, [], () => {})).toThrow("window()");
  });

  test("an endless axis cannot be collected or reduced", async () => {
    const s: NdStream = NdStream.spec([3]);
    expect(s.toArray()).rejects.toThrow(UnboundedError);
    expect(() => s.sum(0 as number)).toThrow(UnboundedError);
  });

  test("a source with the wrong frame size fails when it runs", async () => {
    const s = NdStream.from([[1, 2]], [3]);
    expect(s.take(1).toArray()).rejects.toThrow(ShapeError);
  });
});

describe("evaluation", () => {
  test("take never pulls more than asked, and releases the source", async () => {
    const pulled: number[] = [];
    let released = false;
    function* source() {
      try {
        for (let i = 0; ; i++) {
          pulled.push(i);
          yield [i];
        }
      } finally {
        released = true;
      }
    }
    const out = await NdStream.from(source(), []).mul(2).take(3).toArray();
    expect([...out.data]).toEqual([0, 2, 4]);
    expect(pulled).toEqual([0, 1, 2]);
    expect(released).toBe(true);
  });

  test("cells broadcast between streams", async () => {
    const a = NdStream.fromArray([1, 2, 3, 4], [2, 1]);
    const b = NdStream.fromArray([10, 20, 30, 40, 50, 60], [3]);
    const out = await a.mul(b).toArray();
    expect(out.shape).toEqual([2, 2, 3]);
    expect([...out.data]).toEqual([10, 20, 30, 20, 40, 60, 120, 150, 180, 160, 200, 240]);
  });

  test("streams with different chunking stay aligned", async () => {
    const values = [0, 1, 2, 3, 4, 5, 6, 7];
    const a = NdStream.fromArray(values, []);
    const b = NdStream.from(() => values.map((v) => [v]), []);
    const out = await a.add(b).toArray();
    expect([...out.data]).toEqual(values.map((v) => v * 2));
  });

  test("one single-pass source can be used twice in an expression", async () => {
    function* counter() {
      for (let i = 0; ; i++) yield [i];
    }
    const s = NdStream.from(counter(), []);
    const out = await s.mul(s).sub(s).take(5).toArray();
    expect([...out.data]).toEqual([0, 0, 2, 6, 12]);
  });

  test("subscribe pushes frames until stopped", async () => {
    const seen: number[] = [];
    await new Promise<void>((resolve) => {
      const stop = NdStream.from(() => [[1], [2], [3], [4]], [])
        .map((x) => x * 10)
        .subscribe((frame) => {
          seen.push(frame[0]!);
          if (seen.length === 2) {
            stop();
            resolve();
          }
        });
    });
    await new Promise((r) => setTimeout(r, 10));
    expect(seen).toEqual([10, 20]);
  });
});

describe("lift and reductions", () => {
  test("a vector function maps over every outer axis", async () => {
    const data = noise(6 * 4 * 3);
    const norm = NdStream.fromArray(data, [4, 3]).lift(1, [], (v, out) => {
      out[0] = Math.hypot(...v);
    });
    const got = await norm.toArray();
    expect(got.shape).toEqual([6, 4]);
    const expected = rows(data, 3).map((v) => Math.hypot(...v));
    got.data.forEach((x, i) => expect(x).toBeCloseTo(expected[i]!, 12));

    const outer = NdStream.spec([2, 3]).lift(1, [3, 3], () => {});
    expect(outer.toString()).toBe("NdStream(∞, 2, 3, 3)");
  });

  test("reductions follow the chosen axis", async () => {
    const x = NdStream.fromArray([1, 2, 3, 4, 5, 6], [2, 3]);
    expect(await x.sum(1).toArray()).toEqual({ shape: [1, 3], data: Float64Array.of(5, 7, 9) });
    expect(await x.sum(2).toArray()).toEqual({ shape: [1, 2], data: Float64Array.of(6, 15) });
    expect([...(await x.max(2).toArray()).data]).toEqual([3, 6]);
    expect([...(await x.min(1).toArray()).data]).toEqual([1, 2, 3]);
    expect([...(await x.index(2, 1).toArray()).data]).toEqual([2, 5]);
  });
});

describe("stream axis", () => {
  test("window is the same for every chunking and step", async () => {
    const values = Array.from({ length: 20 }, (_, i) => i);
    for (const step of [1, 2, 3, 6]) {
      const batch = await NdStream.fromArray(values, [2]).window(4, step).toArray();
      expect(batch.shape).toEqual([Math.floor((10 - 4) / step) + 1, 4, 2]);
      expect([...batch.data.slice(0, 8)]).toEqual(values.slice(0, 8));

      const live = await NdStream.from(() => rows(values, 2), [2])
        .window(4, step)
        .take(batch.shape[0]!)
        .toArray();
      expect(live).toEqual(batch);
    }
  });

  test("scan, skip and frames", async () => {
    const x = NdStream.fromArray([1, 2, 3, 4, 5, 6], []);
    const running = x.scan([], [0], (state, frame) => {
      state[0]! += frame[0]!;
    });
    expect([...(await running.toArray()).data]).toEqual([1, 3, 6, 10, 15, 21]);
    expect(await x.skip(4).toArray()).toEqual({ shape: [2], data: Float64Array.of(5, 6) });
    expect(x.skip(4).take(1).length).toBe(1);

    const frames: number[] = [];
    for await (const frame of x.map((v) => v * 10)) frames.push(frame[0]!);
    expect(frames).toEqual([10, 20, 30, 40, 50, 60]);
  });
});

describe("arrays of streams", () => {
  const ticker = (values: number[], everyMs: number) =>
    async function* () {
      for (const v of values) {
        await new Promise((r) => setTimeout(r, everyMs));
        yield [v];
      }
    };

  test("stack joins streams along a new axis and unstack splits them again", async () => {
    const a = NdStream.fromArray([1, 2, 3, 4, 5, 6], [2]);
    const b = NdStream.from(() => [[10, 20], [30, 40], [50, 60]], [2]);
    const both = NdStream.stack([a, b]);
    expect(both.toString()).toBe("NdStream(3, 2, 2)");
    const joined = await both.toArray();
    expect(joined.shape).toEqual([3, 2, 2]);
    expect([...joined.data]).toEqual([1, 2, 10, 20, 3, 4, 30, 40, 5, 6, 50, 60]);

    const [first, second] = both.unstack();
    expect([...(await first!.toArray()).data]).toEqual([1, 2, 3, 4, 5, 6]);
    expect([...(await second!.toArray()).data]).toEqual([10, 20, 30, 40, 50, 60]);

    // The same lifted code works on the stream of arrays and the array of streams.
    const viaStack = await both.sum(1).toArray();
    const viaStreams = await a.add(b).toArray();
    expect(viaStack).toEqual(viaStreams);

    const columns = NdStream.fromArray([1, 2, 3, 4, 5, 6], [3]).unstack(1);
    expect(columns.length).toBe(3);
    expect([...(await columns[2]!.toArray()).data]).toEqual([3, 6]);
  });

  test("stack checks shapes when it is built", () => {
    const a: NdStream = NdStream.spec([2]);
    const b: NdStream = NdStream.spec([3]);
    expect(() => NdStream.stack([a, b])).toThrow(ShapeError);
    expect(() => NdStream.stack([])).toThrow(ShapeError);
    const short: NdStream = NdStream.fromArray([1, 2], []);
    const long: NdStream = NdStream.fromArray([1, 2, 3], []);
    expect(() => NdStream.stack([short, long])).toThrow("different lengths");
    expect(() => (a as NdStream).unstack(2 as number)).toThrow(ShapeError);
  });

  test("latest emits whenever any input ticks, holding the others", async () => {
    const fast = NdStream.from(ticker([1, 2, 3, 4], 20), []); // ticks at 20, 40, 60, 80 ms
    const slow = NdStream.from(ticker([100, 200], 50), []); // ticks at 50, 100 ms
    const seen: number[][] = [];
    for await (const frame of NdStream.latest([fast, slow])) seen.push([...frame]);
    // Nothing until both have ticked; then one frame per tick of either.
    expect(seen[0]).toEqual([2, 100]);
    expect(seen.at(-1)).toEqual([4, 200]);
    expect(seen.length).toBe(4);
    expect(NdStream.latest([fast, slow]).shape).toEqual([Infinity, 2]);
  });

  test("share lets several consumers read one single-pass source", async () => {
    let subscriptions = 0;
    async function* source() {
      subscriptions++;
      for (let i = 1; i <= 4; i++) {
        await new Promise((r) => setTimeout(r, 2));
        yield [i, i * 10];
      }
    }
    const shared = NdStream.from(source(), [2]).share();
    const [left, right] = shared.unstack();
    const [l, r] = await Promise.all([left!.take(4).toArray(), right!.take(4).toArray()]);
    expect([...l.data]).toEqual([1, 2, 3, 4]);
    expect([...r.data]).toEqual([10, 20, 30, 40]);
    expect(subscriptions).toBe(1);
  });
});

describe("reactive bridges", () => {
  /** A minimal hot subject with the RxJS observer contract. */
  function subject() {
    const observers = new Set<{ next?(v: number[]): void; complete?(): void }>();
    return {
      subscribers: () => observers.size,
      next: (v: number[]) => observers.forEach((o) => o.next?.(v)),
      complete: () => observers.forEach((o) => o.complete?.()),
      subscribe(o: { next?(v: number[]): void; complete?(): void }) {
        observers.add(o);
        return { unsubscribe: () => void observers.delete(o) };
      },
    };
  }

  test("fromObservable turns pushed values into a stream and unsubscribes", async () => {
    const clicks = subject();
    const doubled = NdStream.fromObservable(clicks, [2]).mul(2).take(2).toArray();
    await Promise.resolve();
    expect(clicks.subscribers()).toBe(1);
    clicks.next([1, 2]);
    clicks.next([3, 4]);
    clicks.next([5, 6]);
    expect([...(await doubled).data]).toEqual([2, 4, 6, 8]);
    expect(clicks.subscribers()).toBe(0);
  });

  test("fromObservable ends when the source completes", async () => {
    const feed = subject();
    const all = NdStream.fromObservable(feed, [1]).take(10).toArray();
    await Promise.resolve();
    feed.next([7]);
    feed.complete();
    expect((await all).shape).toEqual([1, 1]);
  });

  test("toObservable pushes frames, completes, and is recognised by RxJS", async () => {
    const observable = NdStream.fromArray([1, 2, 3], []).map((x) => x + 1).toObservable();
    const seen: number[] = [];
    await new Promise<void>((resolve) => {
      observable.subscribe({ next: (f) => seen.push(f[0]!), complete: resolve });
    });
    expect(seen).toEqual([2, 3, 4]);
    const key = (Symbol as unknown as { observable?: symbol }).observable ?? "@@observable";
    const interop = (observable as unknown as Record<PropertyKey, () => unknown>)[key]!;
    expect(interop()).toBe(observable);
  });

  test("toStore holds the latest frame and runs only while someone listens", async () => {
    let running = 0;
    async function* source() {
      running++;
      try {
        for (let i = 1; ; i++) {
          await new Promise((r) => setTimeout(r, 2));
          yield [i];
        }
      } finally {
        running--;
      }
    }
    const store = NdStream.from(() => source(), [1]).toStore([0]);
    expect([...store.get()!]).toEqual([0]);
    expect(running).toBe(0);

    const values: number[] = [];
    const stop = await new Promise<() => void>((resolve) => {
      const unsubscribe = store.subscribe((v) => {
        values.push(v![0]!);
        if (values.length === 4) resolve(() => unsubscribe());
      });
    });
    stop();
    expect(values).toEqual([0, 1, 2, 3]);
    expect([...store.get()!]).toEqual([3]);
    await new Promise((r) => setTimeout(r, 15));
    expect(running).toBe(0);
  });
});

describe("RxJS", () => {
  test("an RxJS Subject feeds a stream", async () => {
    const readings = new Subject<number[]>();
    const total = NdStream.fromObservable(readings, [3]).sum(1).take(2).toArray();
    await Promise.resolve();
    readings.next([1, 2, 3]);
    readings.next([10, 20, 30]);
    expect([...(await total).data]).toEqual([6, 60]);
    expect(readings.observed).toBe(false);
  });

  test("a stream becomes an RxJS Observable", async () => {
    const stream = NdStream.fromArray([1, 2, 3, 4, 5, 6], [2]).mul(10);
    const rows = await firstValueFrom(
      from(stream).pipe(
        map((frame) => [...frame]),
        take(2),
        toArray(),
      ),
    );
    expect(rows).toEqual([
      [10, 20],
      [30, 40],
    ]);
  });
});
