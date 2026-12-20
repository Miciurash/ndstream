import { describe, expect, test } from "bun:test";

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
