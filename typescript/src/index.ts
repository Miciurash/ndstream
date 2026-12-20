/**
 * ndstream: N-dimensional arrays whose first axis may never end.
 *
 * An `NdStream` has a shape like `(T, 4, 3)`. Axis 0 is the stream axis: a
 * known length for stored data, or `Infinity` for a live feed. The remaining
 * axes are the cell shape of one frame.
 *
 * Data moves through the graph in chunks of `k` frames. Stored data is one
 * large chunk and a live feed is many small ones, so the same code path serves
 * both. Shapes are checked when an expression is built: by the type checker
 * when cell shapes are literal tuples, and by a `ShapeError` otherwise.
 */

export type Shape = readonly number[];

/** Shapes do not agree. Thrown while building an expression. */
export class ShapeError extends Error {
  override name = "ShapeError";
}

/** The operation needs the whole stream axis, and it never ends. */
export class UnboundedError extends Error {
  override name = "UnboundedError";
}

/** `frames` consecutive frames, stored row-major in `data`. */
export interface Chunk {
  frames: number;
  data: Float64Array;
}

export type Frame = ArrayLike<number>;
export type Frames = Iterable<Frame> | AsyncIterable<Frame>;
/** Frames, or a function that returns a fresh run of frames each time. */
export type Source = Frames | (() => Frames);

/** The observer shape shared by RxJS and the TC39 Observable proposal. */
export interface Observer<T> {
  next?(value: T): void;
  error?(error: unknown): void;
  complete?(): void;
}

/** Anything that can be subscribed to: an RxJS Observable, a Subject, ... */
export interface Subscribable<T> {
  subscribe(observer: Observer<T>): { unsubscribe(): void } | (() => void) | void;
}

/** What `toObservable` returns. */
export interface ObservableLike<T> {
  subscribe(observer: Observer<T>): { unsubscribe(): void };
}

/** A value that changes over time, in the shape Svelte calls a store. */
export interface Store<T> {
  /** The most recent value. */
  get(): T;
  /** Calls `listener` now and on every change; returns a function that stops it. */
  subscribe(listener: (value: T) => void): () => void;
}

// ----------------------------------------------------------- type-level shapes

type Mutable<T> = { -readonly [K in keyof T]: T[K] };

type BroadcastDim<A extends number, B extends number> = number extends A
  ? number
  : number extends B
    ? number
    : A extends 1
      ? B
      : B extends 1
        ? A
        : A extends B
          ? A
          : never;

/** NumPy-style broadcast of two cell shapes; `never` if they do not agree. */
export type Broadcast<A extends Shape, B extends Shape> = number[] extends A
  ? number[]
  : number[] extends B
    ? number[]
    : A extends readonly [...infer AI extends number[], infer AL extends number]
      ? B extends readonly [...infer BI extends number[], infer BL extends number]
        ? [BroadcastDim<AL, BL>] extends [never]
          ? never
          : [Broadcast<AI, BI>] extends [never]
            ? never
            : Broadcast<AI, BI> extends infer R extends number[]
              ? [...R, BroadcastDim<AL, BL>]
              : never
        : Mutable<A>
      : Mutable<B>;

type DropLast<C extends Shape, N extends number, Acc extends unknown[] = []> =
  Acc["length"] extends N
    ? Mutable<C>
    : C extends readonly [...infer I extends number[], number]
      ? DropLast<I, N, [...Acc, unknown]>
      : never;

/** Cell shape after lifting a rank-`R` function with output cell `O`. */
export type Lifted<C extends Shape, R extends number, O extends Shape> = number[] extends C
  ? number[]
  : number extends R
    ? number[]
    : [DropLast<C, R>] extends [never]
      ? never
      : DropLast<C, R> extends infer F extends number[]
        ? [...F, ...Mutable<O>]
        : never;

/* eslint-disable @typescript-eslint/no-explicit-any */
type CellOf<S> = S extends NdStream<infer C> ? C : never;

type RemoveAt<S extends Shape, I extends number, Acc extends number[] = []> =
  S extends readonly [infer H extends number, ...infer R extends number[]]
    ? Acc["length"] extends I
      ? [...Acc, ...R]
      : RemoveAt<R, I, [...Acc, H]>
    : never;

/** Cell shape after removing axis `A`, counted from the stream axis. */
export type DropAxis<C extends Shape, A extends number> = number[] extends C
  ? number[]
  : number extends A
    ? number[]
    : A extends 0
      ? never
      : [RemoveAt<[number, ...C], A>] extends [never]
        ? never
        : RemoveAt<[number, ...C], A> extends readonly [number, ...infer R extends number[]]
          ? R
          : never;

/**
 * Turns a `never` result into a compile error: the call then demands an extra
 * argument whose label says what is wrong.
 */
type Must<T, Message extends string> = [T] extends [never] ? [error: Message] : [];
type BroadcastCheck<A extends Shape, B extends Shape> = Must<
  Broadcast<A, B>,
  "cell shapes do not broadcast"
>;
type AxisCheck<C extends Shape, A extends number> = Must<
  DropAxis<C, A>,
  "axis must be a cell axis (1 or more) that exists"
>;
type LiftCheck<C extends Shape, R extends number, O extends Shape> = Must<
  Lifted<C, R, O>,
  "rank is larger than the rank of a frame"
>;

// --------------------------------------------------------------------- helpers

type ChunkIter = AsyncIterator<Chunk>;

const size = (shape: Shape): number => shape.reduce((a, b) => a * b, 1);

const fmt = (length: number, cell: Shape): string =>
  `(${[length === Infinity ? "∞" : length, ...cell].join(", ")})`;

const iter = (it: ChunkIter): AsyncIterable<Chunk> => ({ [Symbol.asyncIterator]: () => it });

function checkCell(cell: Shape): void {
  for (const d of cell) {
    if (!Number.isInteger(d) || d < 1) {
      throw new ShapeError(`cell shape [${cell.join(", ")}] must hold positive integers`);
    }
  }
}

function broadcastShapes(a: Shape, b: Shape): number[] | null {
  const rank = Math.max(a.length, b.length);
  const out: number[] = [];
  for (let i = 0; i < rank; i++) {
    const da = i < rank - a.length ? 1 : a[i - (rank - a.length)]!;
    const db = i < rank - b.length ? 1 : b[i - (rank - b.length)]!;
    if (da === db || db === 1) out.push(da);
    else if (da === 1) out.push(db);
    else return null;
  }
  return out;
}

/** For every flat index of `out`, the flat index of `src` it reads from. */
function indexMap(src: Shape, out: Shape): Int32Array {
  const n = size(out);
  const off = out.length - src.length;
  const idx = new Array<number>(out.length).fill(0);
  const map = new Int32Array(n);
  for (let j = 0; j < n; j++) {
    let flat = 0;
    for (let d = 0; d < src.length; d++) {
      flat = flat * src[d]! + (src[d] === 1 ? 0 : idx[d + off]!);
    }
    map[j] = flat;
    for (let d = out.length - 1; d >= 0; d--) {
      if (++idx[d]! < out[d]!) break;
      idx[d] = 0;
    }
  }
  return map;
}

/** Split one iterator among `n` consumers, buffering only what lags behind. */
function tee(src: ChunkIter, n: number): ChunkIter[] {
  const queues: (Chunk[] | null)[] = Array.from({ length: n }, () => []);
  let done = false;
  let open = n;
  let pending: Promise<void> | null = null;
  const pull = async (): Promise<void> => {
    const r = await src.next();
    if (r.done) done = true;
    else for (const q of queues) q?.push(r.value);
  };
  return queues.map((_, i) => ({
    async next(): Promise<IteratorResult<Chunk>> {
      const q = queues[i];
      if (!q) return { done: true, value: undefined };
      while (q.length === 0 && !done) {
        pending ??= pull().finally(() => {
          pending = null;
        });
        await pending;
      }
      const value = q.shift();
      return value ? { done: false, value } : { done: true, value: undefined };
    },
    async return(): Promise<IteratorResult<Chunk>> {
      if (queues[i]) {
        queues[i] = null;
        if (--open === 0) await src.return?.();
      }
      return { done: true, value: undefined };
    },
  }));
}

interface Piece {
  chunk: Chunk;
  offset: number;
}

/** Pull from several iterators and hand out pieces cut to a common length. */
async function* aligned(its: ChunkIter[]): AsyncGenerator<{ frames: number; pieces: Piece[] }> {
  const bufs: (Piece | undefined)[] = its.map(() => undefined);
  try {
    for (;;) {
      for (let i = 0; i < its.length; i++) {
        if (bufs[i]) continue;
        const r = await its[i]!.next();
        if (r.done) return;
        bufs[i] = { chunk: r.value, offset: 0 };
      }
      const pieces = bufs.map((b) => ({ ...b! }));
      const frames = Math.min(...pieces.map((p) => p.chunk.frames - p.offset));
      yield { frames, pieces };
      bufs.forEach((b, i) => {
        if ((b!.offset += frames) === b!.chunk.frames) bufs[i] = undefined;
      });
    }
  } finally {
    for (const it of its) await it.return?.();
  }
}

/** Turn a push source into pull: each iteration subscribes, buffering what arrives. */
function observe(source: Subscribable<Frame>): AsyncIterable<Frame> {
  return {
    [Symbol.asyncIterator]() {
      const queue: Frame[] = [];
      let finished = false;
      let failure: { error: unknown } | undefined;
      let wake: (() => void) | undefined;
      const notify = (): void => {
        wake?.();
        wake = undefined;
      };
      const subscription = source.subscribe({
        next(value) {
          queue.push(value);
          notify();
        },
        error(error) {
          failure = { error };
          notify();
        },
        complete() {
          finished = true;
          notify();
        },
      });
      return {
        async next(): Promise<IteratorResult<Frame>> {
          for (;;) {
            if (queue.length) return { done: false, value: queue.shift()! };
            if (failure) throw failure.error;
            if (finished) return { done: true, value: undefined };
            await new Promise<void>((resolve) => (wake = resolve));
          }
        },
        async return(): Promise<IteratorResult<Frame>> {
          if (typeof subscription === "function") subscription();
          else subscription?.unsubscribe();
          return { done: true, value: undefined };
        },
      };
    },
  };
}

function sameCells(what: string, streams: readonly AnyStream[]): void {
  if (streams.length === 0) throw new ShapeError(`${what} needs at least one stream`);
  const first = streams[0]!.cell;
  for (const s of streams) {
    if (s.cell.length !== first.length || s.cell.some((d: number, i: number) => d !== first[i])) {
      throw new ShapeError(
        `${what}: cell shapes [${first.join(", ")}] and [${s.cell.join(", ")}] differ`,
      );
    }
  }
}

const sum = (lane: Float64Array): number => {
  let s = 0;
  for (const x of lane) s += x;
  return s;
};

// -------------------------------------------------------------------- NdStream

type AnyStream = NdStream<any>;

/** An N-dimensional array whose first axis is a bounded or unbounded stream. */
export class NdStream<C extends Shape = number[]> implements AsyncIterable<Float64Array> {
  /** Shape of one frame. */
  readonly cell: C;

  private constructor(
    /** Length of the stream axis; `Infinity` for a live feed. */
    readonly length: number,
    cell: Shape,
    private readonly parents: AnyStream[],
    private readonly make: (its: ChunkIter[]) => ChunkIter,
  ) {
    this.cell = [...cell] as unknown as C;
  }

  // -------------------------------------------------------------------- sources

  /** A bounded stream over stored data, row-major, `data.length / size(cell)` frames. */
  static fromArray<const C extends Shape>(data: ArrayLike<number>, cell: C): NdStream<Mutable<C>> {
    checkCell(cell);
    const frames = data.length / size(cell);
    if (!Number.isInteger(frames)) {
      throw new ShapeError(
        `${data.length} values cannot be split into frames of shape [${cell.join(", ")}]`,
      );
    }
    const chunk: Chunk = { frames, data: Float64Array.from(data) };
    return new NdStream(frames, cell, [], async function* () {
      if (frames > 0) yield chunk;
    });
  }

  /**
   * A live stream fed one frame at a time, from any sync or async iterable.
   * Pass a function to get a fresh run each time the stream is evaluated.
   */
  static from<const C extends Shape>(source: Source, cell: C): NdStream<Mutable<C>> {
    checkCell(cell);
    const cs = size(cell);
    return new NdStream(Infinity, cell, [], async function* () {
      const frames = typeof source === "function" ? source() : source;
      for await (const frame of frames) {
        if (frame.length !== cs) {
          throw new ShapeError(
            `source produced a frame of ${frame.length} values for cell shape [${cell.join(", ")}]`,
          );
        }
        yield { frames: 1, data: Float64Array.from(frame) };
      }
    });
  }

  /**
   * A live stream fed by anything with `subscribe`: an RxJS Observable or
   * Subject, a DOM-event wrapper, and so on. Each evaluation subscribes afresh
   * and unsubscribes when it stops. Frames that arrive faster than they are
   * consumed are buffered without limit.
   */
  static fromObservable<const C extends Shape>(
    source: Subscribable<Frame>,
    cell: C,
  ): NdStream<Mutable<C>> {
    return NdStream.from(() => observe(source), cell);
  }

  /**
   * Turn an array of streams into one stream with a new first cell axis:
   * N streams of shape `(T, ...cell)` become one of shape `(T, N, ...cell)`.
   * Frames are paired by position, so frame `k` holds frame `k` of every input.
   */
  static stack<const T extends readonly AnyStream[]>(
    streams: T,
  ): NdStream<[T["length"], ...CellOf<T[number]>]> {
    sameCells("stack", streams);
    const bounded = streams.filter((s) => s.bounded).map((s) => s.length);
    if (new Set(bounded).size > 1) {
      throw new ShapeError(`stack: stream axes have different lengths: ${bounded.join(", ")}`);
    }
    const cell = streams[0]!.cell as Shape;
    const cs = size(cell);
    const n = streams.length;
    return new NdStream(bounded[0] ?? Infinity, [n, ...cell], [...streams], async function* (its) {
      for await (const { frames, pieces } of aligned(its)) {
        const data = new Float64Array(frames * n * cs);
        pieces.forEach(({ chunk, offset }, i) => {
          for (let t = 0; t < frames; t++) {
            const from = (offset + t) * cs;
            data.set(chunk.data.subarray(from, from + cs), (t * n + i) * cs);
          }
        });
        yield { frames, data };
      }
    });
  }

  /**
   * Like `stack`, for streams that tick at their own pace: a frame is emitted
   * whenever any input produces one, holding the most recent frame of the
   * others (the "combine latest" of reactive libraries). Nothing is emitted
   * until every input has produced a frame. The result is treated as
   * unbounded, because how many frames it yields depends on timing.
   */
  static latest<const T extends readonly AnyStream[]>(
    streams: T,
  ): NdStream<[T["length"], ...CellOf<T[number]>]> {
    sameCells("latest", streams);
    const cell = streams[0]!.cell as Shape;
    const cs = size(cell);
    const n = streams.length;
    return new NdStream(Infinity, [n, ...cell], [...streams], async function* (its) {
      const current = new Float64Array(n * cs);
      const seen = new Array<boolean>(n).fill(false);
      let missing = n;
      type Arrival = { i: number; r: IteratorResult<Chunk> };
      const pending = new Map<number, Promise<Arrival>>();
      const pull = (i: number): void => {
        pending.set(
          i,
          its[i]!.next().then((r) => ({ i, r })),
        );
      };
      its.forEach((_, i) => pull(i));
      try {
        while (pending.size > 0) {
          const { i, r } = await Promise.race(pending.values());
          pending.delete(i);
          if (r.done) continue; // this input ended; the others carry on with its last frame
          pull(i);
          const out: Float64Array[] = [];
          for (let t = 0; t < r.value.frames; t++) {
            current.set(r.value.data.subarray(t * cs, (t + 1) * cs), i * cs);
            if (!seen[i]) {
              seen[i] = true;
              missing--;
            }
            if (missing === 0) out.push(current.slice());
          }
          if (out.length === 0) continue;
          const data = new Float64Array(out.length * n * cs);
          out.forEach((frame, t) => data.set(frame, t * n * cs));
          yield { frames: out.length, data };
        }
      } finally {
        // Not awaited: an input that is waiting for its next frame would
        // otherwise hold up everything that is shutting down.
        for (const it of its) void it.return?.()?.catch(() => {});
      }
    });
  }

  /** A stream with a shape and no data, for checking a pipeline before it runs. */
  static spec<const C extends Shape>(cell: C): NdStream<Mutable<C>> {
    checkCell(cell);
    // eslint-disable-next-line require-yield
    return new NdStream(Infinity, cell, [], async function* () {
      throw new Error("a spec stream carries no data; it exists only for shape checks");
    });
  }

  // ---------------------------------------------------------------------- shape

  /** Full shape; the stream axis is `Infinity` when unbounded. */
  get shape(): number[] {
    return [this.length, ...this.cell];
  }

  get rank(): number {
    return 1 + this.cell.length;
  }

  get bounded(): boolean {
    return Number.isFinite(this.length);
  }

  toString(): string {
    return `NdStream${fmt(this.length, this.cell)}`;
  }

  // ----------------------------------------------------------------- evaluation

  private run(): ChunkIter {
    const counts = new Map<AnyStream, number>();
    const count = (s: AnyStream): void => {
      const c = (counts.get(s) ?? 0) + 1;
      counts.set(s, c);
      if (c === 1) s.parents.forEach(count);
    };
    count(this);
    const pool = new Map<AnyStream, ChunkIter[]>();
    const get = (s: AnyStream): ChunkIter => {
      let handles = pool.get(s);
      if (!handles) {
        const it = s.make(s.parents.map(get));
        const n = counts.get(s)!;
        handles = n > 1 ? tee(it, n) : [it];
        pool.set(s, handles);
      }
      return handles.pop()!;
    };
    return get(this);
  }

  private unary(cell: Shape, f: (c: Chunk) => Chunk): AnyStream {
    return new NdStream(this.length, cell, [this], async function* ([it]) {
      for await (const c of iter(it!)) yield f(c);
    });
  }

  // ---------------------------------------------------------------- elementwise

  /** Apply `f` to every value. */
  map(f: (x: number) => number): NdStream<C> {
    return this.unary(this.cell, (c) => ({ frames: c.frames, data: c.data.map(f) }));
  }

  /** Combine with another stream or a number; cells broadcast like NumPy. */
  zipWith(other: number, f: (a: number, b: number) => number): NdStream<C>;
  zipWith<B extends Shape>(
    other: NdStream<B>,
    f: (a: number, b: number) => number,
    ...check: BroadcastCheck<C, B>
  ): NdStream<Broadcast<C, B>>;
  zipWith(
    other: AnyStream | number,
    f: (a: number, b: number) => number,
    ..._check: unknown[]
  ): AnyStream {
    if (typeof other === "number") return this.map((x) => f(x, other));
    if (this.bounded && other.bounded && this.length !== other.length) {
      throw new ShapeError(
        `stream axes have different lengths: ${fmt(this.length, this.cell)} and ` +
          fmt(other.length, other.cell),
      );
    }
    const cell = broadcastShapes(this.cell, other.cell);
    if (!cell) {
      throw new ShapeError(
        `cell shapes [${this.cell.join(", ")}] and [${other.cell.join(", ")}] do not broadcast`,
      );
    }
    const [sa, sb, so] = [size(this.cell), size(other.cell), size(cell)];
    const ia = indexMap(this.cell, cell);
    const ib = indexMap(other.cell, cell);
    const length = Math.min(this.length, other.length);
    return new NdStream(length, cell, [this, other], async function* ([a, b]) {
      let ca: Chunk | undefined;
      let cb: Chunk | undefined;
      let oa = 0;
      let ob = 0;
      try {
        for (;;) {
          if (!ca) {
            const r = await a!.next();
            if (r.done) return;
            [ca, oa] = [r.value, 0];
          }
          if (!cb) {
            const r = await b!.next();
            if (r.done) return;
            [cb, ob] = [r.value, 0];
          }
          const k = Math.min(ca.frames - oa, cb.frames - ob);
          const data = new Float64Array(k * so);
          for (let t = 0; t < k; t++) {
            const pa = (oa + t) * sa;
            const pb = (ob + t) * sb;
            const po = t * so;
            for (let j = 0; j < so; j++) {
              data[po + j] = f(ca.data[pa + ia[j]!]!, cb.data[pb + ib[j]!]!);
            }
          }
          yield { frames: k, data };
          if ((oa += k) === ca.frames) ca = undefined;
          if ((ob += k) === cb.frames) cb = undefined;
        }
      } finally {
        await a!.return?.();
        await b!.return?.();
      }
    });
  }

  add(other: number): NdStream<C>;
  add<B extends Shape>(other: NdStream<B>, ...check: BroadcastCheck<C, B>): NdStream<Broadcast<C, B>>;
  add(other: any, ..._check: unknown[]): AnyStream {
    return this.zipWith(other, (a, b) => a + b);
  }

  sub(other: number): NdStream<C>;
  sub<B extends Shape>(other: NdStream<B>, ...check: BroadcastCheck<C, B>): NdStream<Broadcast<C, B>>;
  sub(other: any, ..._check: unknown[]): AnyStream {
    return this.zipWith(other, (a, b) => a - b);
  }

  mul(other: number): NdStream<C>;
  mul<B extends Shape>(other: NdStream<B>, ...check: BroadcastCheck<C, B>): NdStream<Broadcast<C, B>>;
  mul(other: any, ..._check: unknown[]): AnyStream {
    return this.zipWith(other, (a, b) => a * b);
  }

  div(other: number): NdStream<C>;
  div<B extends Shape>(other: NdStream<B>, ...check: BroadcastCheck<C, B>): NdStream<Broadcast<C, B>>;
  div(other: any, ..._check: unknown[]): AnyStream {
    return this.zipWith(other, (a, b) => a / b);
  }

  // ----------------------------------------------------------------------- lift

  /**
   * Lift a function written for rank-`rank` cells over every outer axis.
   *
   * `f` reads one cell (the trailing `rank` axes, row-major) and writes one
   * output cell of shape `outShape`. All outer axes, including the stream
   * axis, are mapped over.
   */
  lift<R extends number, const O extends Shape>(
    rank: R,
    outShape: O,
    f: (cell: Float64Array, out: Float64Array) => void,
    ..._check: LiftCheck<C, R, O>
  ): NdStream<Lifted<C, R, O>> {
    if (rank > this.cell.length) {
      throw new ShapeError(
        `lift needs rank-${rank} cells but frames of ${fmt(this.length, this.cell)} have rank ` +
          `${this.cell.length}; the stream axis cannot be part of a cell, use window() to ` +
          "bring time into the cell",
      );
    }
    checkCell(outShape);
    const split = this.cell.length - rank;
    const frame = this.cell.slice(0, split);
    const [nIn, nOut, perFrame] = [size(this.cell.slice(split)), size(outShape), size(frame)];
    return this.unary([...frame, ...outShape], (c) => {
      const n = c.frames * perFrame;
      const data = new Float64Array(n * nOut);
      for (let j = 0; j < n; j++) {
        f(c.data.subarray(j * nIn, (j + 1) * nIn), data.subarray(j * nOut, (j + 1) * nOut));
      }
      return { frames: c.frames, data };
    });
  }

  // ----------------------------------------------------------------- reductions

  /**
   * Reduce one cell axis with `f`, which receives each lane along that axis.
   * `axis` counts from the stream axis, so the first cell axis is 1.
   */
  reduce<A extends number>(
    axis: A,
    f: (lane: Float64Array) => number,
    ..._check: AxisCheck<C, A>
  ): NdStream<DropAxis<C, A>> {
    return this.reduceBy(axis, f);
  }

  private reduceBy(axis: number, f: (lane: Float64Array) => number): AnyStream {
    if (axis === 0) {
      if (!this.bounded) {
        throw new UnboundedError(
          `axis 0 of ${fmt(this.length, this.cell)} never ends; reduce a window instead ` +
            "(window(n) then axis 1) or use scan()",
        );
      }
      throw new ShapeError(
        "reducing the stream axis gives a constant, not a stream; " +
          "use toArray(), or scan() for a running value",
      );
    }
    if (!Number.isInteger(axis) || axis < 0 || axis > this.cell.length) {
      throw new ShapeError(`axis ${axis} is out of range for shape ${fmt(this.length, this.cell)}`);
    }
    const j = axis - 1;
    const outer = size(this.cell.slice(0, j));
    const n = this.cell[j]!;
    const inner = size(this.cell.slice(j + 1));
    const cs = outer * n * inner;
    const cell = this.cell.filter((_, d) => d !== j);
    return this.unary(cell, (c) => {
      const data = new Float64Array(c.frames * outer * inner);
      const lane = new Float64Array(n);
      let p = 0;
      for (let t = 0; t < c.frames; t++) {
        const base = t * cs;
        for (let o = 0; o < outer; o++) {
          for (let i = 0; i < inner; i++) {
            for (let q = 0; q < n; q++) lane[q] = c.data[base + (o * n + q) * inner + i]!;
            data[p++] = f(lane);
          }
        }
      }
      return { frames: c.frames, data };
    });
  }

  sum<A extends number>(axis: A, ..._check: AxisCheck<C, A>): NdStream<DropAxis<C, A>> {
    return this.reduceBy(axis, sum);
  }

  mean<A extends number>(axis: A, ..._check: AxisCheck<C, A>): NdStream<DropAxis<C, A>> {
    return this.reduceBy(axis, (lane) => sum(lane) / lane.length);
  }

  /** Population standard deviation along a cell axis. */
  std<A extends number>(axis: A, ..._check: AxisCheck<C, A>): NdStream<DropAxis<C, A>> {
    return this.reduceBy(axis, (lane) => {
      const m = sum(lane) / lane.length;
      let v = 0;
      for (const x of lane) v += (x - m) * (x - m);
      return Math.sqrt(v / lane.length);
    });
  }

  min<A extends number>(axis: A, ..._check: AxisCheck<C, A>): NdStream<DropAxis<C, A>> {
    return this.reduceBy(axis, (lane) => lane.reduce((a, b) => Math.min(a, b), Infinity));
  }

  max<A extends number>(axis: A, ..._check: AxisCheck<C, A>): NdStream<DropAxis<C, A>> {
    return this.reduceBy(axis, (lane) => lane.reduce((a, b) => Math.max(a, b), -Infinity));
  }

  /** Select position `i` along a cell axis, removing that axis. */
  index<A extends number>(
    axis: A,
    i: number,
    ..._check: AxisCheck<C, A>
  ): NdStream<DropAxis<C, A>> {
    if (axis === 0) {
      throw new ShapeError("axis 0 is the stream axis; use take() or skip() to cut it");
    }
    const dim = this.cell[axis - 1];
    if (dim !== undefined && (!Number.isInteger(i) || i < 0 || i >= dim)) {
      throw new ShapeError(
        `index ${i} is out of range for axis ${axis} of ${fmt(this.length, this.cell)}`,
      );
    }
    return this.reduceBy(axis, (lane) => lane[i]!);
  }

  // ---------------------------------------------------------------- stream axis

  /**
   * Sliding windows over the stream axis: `(T, ...cell)` becomes
   * `(T', size, ...cell)`. This is how time is reduced on an endless stream.
   */
  window<N extends number>(windowSize: N, step = 1): NdStream<[N, ...C]> {
    if (!Number.isInteger(windowSize) || !Number.isInteger(step) || windowSize < 1 || step < 1) {
      throw new ShapeError("window needs whole numbers with size >= 1 and step >= 1");
    }
    if (this.bounded && this.length < windowSize) {
      throw new ShapeError(
        `window of ${windowSize} is longer than the stream axis of ${fmt(this.length, this.cell)}`,
      );
    }
    const length = this.bounded ? Math.floor((this.length - windowSize) / step) + 1 : Infinity;
    const cs = size(this.cell);
    return new NdStream(length, [windowSize, ...this.cell], [this], async function* ([it]) {
      let buf = new Float64Array(0);
      let skip = 0;
      for await (const c of iter(it!)) {
        let start = 0;
        if (skip > 0) {
          if (skip >= c.frames) {
            skip -= c.frames;
            continue;
          }
          [start, skip] = [skip, 0];
        }
        const joined = new Float64Array(buf.length + c.data.length - start * cs);
        joined.set(buf);
        joined.set(c.data.subarray(start * cs), buf.length);
        buf = joined;
        const n = buf.length / cs;
        if (n < windowSize) continue;
        const m = Math.floor((n - windowSize) / step) + 1;
        const data = new Float64Array(m * windowSize * cs);
        for (let w = 0; w < m; w++) {
          data.set(buf.subarray(w * step * cs, (w * step + windowSize) * cs), w * windowSize * cs);
        }
        const consumed = m * step;
        if (consumed > n) {
          skip = consumed - n;
          buf = new Float64Array(0);
        } else {
          buf = buf.slice(consumed * cs);
        }
        yield { frames: m, data };
      }
    });
  }

  /**
   * Running fold: for every frame, `f(state, frame)` updates the state in
   * place and a copy of the state is emitted.
   */
  scan<const S extends Shape>(
    stateShape: S,
    init: ArrayLike<number>,
    f: (state: Float64Array, frame: Float64Array) => void,
  ): NdStream<Mutable<S>> {
    checkCell(stateShape);
    if (init.length !== size(stateShape)) {
      throw new ShapeError(
        `scan: ${init.length} initial values cannot fill state shape [${stateShape.join(", ")}]`,
      );
    }
    const cs = size(this.cell);
    return new NdStream(this.length, stateShape, [this], async function* ([it]) {
      const state = Float64Array.from(init);
      for await (const c of iter(it!)) {
        const data = new Float64Array(c.frames * state.length);
        for (let t = 0; t < c.frames; t++) {
          f(state, c.data.subarray(t * cs, (t + 1) * cs));
          data.set(state, t * state.length);
        }
        yield { frames: c.frames, data };
      }
    });
  }

  /** The first `n` frames. Never pulls more than `n` from upstream. */
  take(n: number): NdStream<C> {
    const cs = size(this.cell);
    return new NdStream(Math.min(n, this.length), this.cell, [this], async function* ([it]) {
      let remaining = n;
      if (remaining <= 0) {
        await it!.return?.();
        return;
      }
      for await (const c of iter(it!)) {
        if (c.frames >= remaining) {
          yield c.frames === remaining
            ? c
            : { frames: remaining, data: c.data.slice(0, remaining * cs) };
          return;
        }
        yield c;
        remaining -= c.frames;
      }
    });
  }

  /** Everything after the first `n` frames. */
  skip(n: number): NdStream<C> {
    const cs = size(this.cell);
    const length = this.bounded ? Math.max(0, this.length - n) : Infinity;
    return new NdStream(length, this.cell, [this], async function* ([it]) {
      let remaining = n;
      for await (const c of iter(it!)) {
        if (remaining >= c.frames) {
          remaining -= c.frames;
          continue;
        }
        yield remaining === 0
          ? c
          : { frames: c.frames - remaining, data: c.data.slice(remaining * cs) };
        remaining = 0;
      }
    });
  }

  // ---------------------------------------------------------- arrays of streams

  /**
   * Turn one stream into an array of streams, one per position along a cell
   * axis: `(T, N, ...rest)` becomes N streams of `(T, ...rest)`. The reverse
   * of `stack`. Used together in one expression the pieces share the source;
   * to consume them separately from a one-shot source, `share()` it first.
   */
  unstack<A extends number = 1>(
    axis?: A,
    ..._check: AxisCheck<C, A>
  ): NdStream<DropAxis<C, A>>[] {
    const at = axis ?? 1;
    const count = this.cell[at - 1];
    if (at === 0 || count === undefined) {
      throw new ShapeError(
        `unstack: axis ${at} is not a cell axis of ${fmt(this.length, this.cell)}`,
      );
    }
    return Array.from({ length: count }, (_, i) => this.reduceBy(at, (lane) => lane[i]!));
  }

  /**
   * Make this stream safe to consume from several places at once: the source
   * is read once and every consumer gets each frame. A consumer that starts
   * late sees frames from that point on. When the last consumer stops, the
   * source is released and the shared stream ends.
   */
  share(): NdStream<C> {
    const upstream = this as AnyStream;
    const queues = new Set<Chunk[]>();
    let source: ChunkIter | undefined;
    let done = false;
    let pending: Promise<void> | null = null;
    const pull = async (): Promise<void> => {
      source ??= upstream.run();
      const r = await source.next();
      if (r.done) done = true;
      else for (const q of queues) q.push(r.value);
    };
    return new NdStream(this.length, this.cell, [], () => {
      const q: Chunk[] = [];
      queues.add(q);
      return {
        async next(): Promise<IteratorResult<Chunk>> {
          while (q.length === 0 && !done && queues.has(q)) {
            pending ??= pull().finally(() => {
              pending = null;
            });
            await pending;
          }
          const value = q.shift();
          return value ? { done: false, value } : { done: true, value: undefined };
        },
        async return(): Promise<IteratorResult<Chunk>> {
          if (queues.delete(q) && queues.size === 0 && !done) {
            done = true;
            void source?.return?.()?.catch(() => {});
          }
          return { done: true, value: undefined };
        },
      };
    });
  }

  // ------------------------------------------------------------------- data out

  /** Chunks of frames, as they arrive. */
  chunks(): AsyncIterable<Chunk> {
    return iter(this.run());
  }

  /** Frames, one at a time, each holding one cell in row-major order. */
  async *frames(): AsyncGenerator<Float64Array> {
    const cs = size(this.cell);
    for await (const c of iter(this.run())) {
      for (let t = 0; t < c.frames; t++) yield c.data.slice(t * cs, (t + 1) * cs);
    }
  }

  [Symbol.asyncIterator](): AsyncGenerator<Float64Array> {
    return this.frames();
  }

  /** Collect a bounded stream into its shape and row-major data. */
  async toArray(): Promise<{ shape: number[]; data: Float64Array }> {
    if (!this.bounded) {
      throw new UnboundedError(
        `cannot collect ${fmt(this.length, this.cell)}; bound it first with take(n)`,
      );
    }
    const parts: Chunk[] = [];
    for await (const c of iter(this.run())) parts.push(c);
    const frames = parts.reduce((n, c) => n + c.frames, 0);
    const data = new Float64Array(frames * size(this.cell));
    let p = 0;
    for (const c of parts) {
      data.set(c.data, p);
      p += c.data.length;
    }
    return { shape: [frames, ...this.cell], data };
  }

  /**
   * Push each frame to `onFrame` as it arrives. Returns a function that stops
   * the subscription and releases the source.
   */
  subscribe(
    onFrame: (frame: Float64Array) => void,
    onError: (error: unknown) => void = (error) => {
      throw error;
    },
    onComplete: () => void = () => {},
  ): () => void {
    const frames = this.frames();
    let stopped = false;
    (async () => {
      for await (const frame of frames) {
        if (stopped) return;
        onFrame(frame);
      }
      if (!stopped) onComplete();
    })().catch((error) => {
      if (!stopped) onError(error);
    });
    return () => {
      stopped = true;
      void frames.return(undefined).catch(() => {});
    };
  }

  /**
   * This stream as an object with `subscribe`, for code that expects the
   * observable contract. It also carries the `Symbol.observable` interop
   * method. Every subscriber starts its own run.
   *
   * With RxJS no conversion is needed: `from(stream)` is an Observable of
   * frames.
   */
  toObservable(): ObservableLike<Float64Array> {
    const subscribe = (observer: Observer<Float64Array>): { unsubscribe(): void } => ({
      unsubscribe: this.subscribe(
        (frame) => observer.next?.(frame),
        (error) => observer.error?.(error),
        () => observer.complete?.(),
      ),
    });
    const observable: Record<PropertyKey, unknown> = { subscribe };
    const interop = (Symbol as unknown as { observable?: symbol }).observable ?? "@@observable";
    observable[interop] = () => observable;
    return observable as unknown as ObservableLike<Float64Array>;
  }

  /**
   * The interop hook RxJS looks for, so that `from(stream)` subscribes to the
   * stream instead of mistaking it for an array because it has a `length`.
   */
  "@@observable"(): ObservableLike<Float64Array> {
    return this.toObservable();
  }

  /**
   * The latest frame as a value that changes over time, for binding to a UI.
   * The result follows the Svelte store contract and fits React's
   * `useSyncExternalStore(store.subscribe, store.get)`. The stream starts
   * running with the first listener and stops when the last one leaves.
   */
  toStore(initial?: ArrayLike<number>): Store<Float64Array | undefined> {
    let value: Float64Array | undefined =
      initial === undefined ? undefined : Float64Array.from(initial);
    const listeners = new Set<(value: Float64Array | undefined) => void>();
    let stop: (() => void) | undefined;
    return {
      get: () => value,
      subscribe: (listener) => {
        listeners.add(listener);
        listener(value);
        stop ??= this.subscribe(
          (frame) => {
            value = frame;
            for (const l of listeners) l(value);
          },
          () => {},
        );
        return () => {
          listeners.delete(listener);
          if (listeners.size === 0) {
            stop?.();
            stop = undefined;
          }
        };
      },
    };
  }
}

// Environments that define Symbol.observable look the hook up under that key.
const observableSymbol = (Symbol as unknown as { observable?: symbol }).observable;
if (observableSymbol) {
  Object.defineProperty(NdStream.prototype, observableSymbol, {
    value: NdStream.prototype["@@observable"],
    configurable: true,
    writable: true,
  });
}
