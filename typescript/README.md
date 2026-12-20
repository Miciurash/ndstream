# ndstream (TypeScript)

N-dimensional arrays whose first axis may never end. Write numeric logic once
and run it on stored history or on a live feed, with shape errors caught by the
type checker before anything runs.

Status: early prototype (0.2.0). Not published to npm (`"private": true`). No
license chosen yet. No runtime dependencies.

## The idea

An `NdStream` has a shape like `(T, 4, 3)`.

- **Axis 0 is the stream axis.** Its length is a number for stored data, or
  `Infinity` for a live feed.
- **The other axes are the cell shape** of one frame, carried in the type:
  `NdStream<[4, 3]>`.
- **Operations lift automatically.** Arithmetic broadcasts over cells, and
  `lift` maps a function written for small cells over every outer axis.
- **Shapes are checked twice.** Literal shapes are checked at compile time.
  Shapes only known at run time (`NdStream<number[]>`) throw a `ShapeError`
  when the expression is built, before data flows.

The model comes from ShapeRank's "every value is a multi-dimensional stream"
and from APL-style rank polymorphism. No ShapeRank code is used.

## Example

```ts
import { NdStream } from "ndstream";

function zscore(x: NdStream<[3]>): NdStream<[3]> {
  const w = x.window(5);                       // NdStream<[5, 3]>
  return w.index(1, 4).sub(w.mean(1)).div(w.std(1).add(1e-9));
}

await zscore(NdStream.fromArray(history, [3])).toArray();        // stored history
for await (const frame of zscore(NdStream.from(feed, [3]))) {}   // live feed
zscore(NdStream.spec([3])).mul(NdStream.spec([4]));              // does not compile
```

Run the full version with `bun run example`.

## Arrays of streams

Reactive code usually starts with several independent streams (one per sensor,
per input field, per socket). `stack` and `latest` turn that array of streams
into one stream with an extra axis, and `unstack` goes back, so the same
lifted code works on either form.

```ts
const sensors = NdStream.stack([left, right]);      // NdStream<[2, 3]>, paired frame by frame
const current = NdStream.latest([price, volume]);   // emits when either ticks, holding the other
const [l, r] = sensors.unstack();                   // NdStream<[3]>[]
const feed = NdStream.from(socket, [3]).share();    // one source, many consumers
```

## Reactive bridges

```ts
import { from, Subject } from "rxjs";

NdStream.fromObservable(subject, [3]);     // RxJS Observable or Subject -> stream
from(stream);                              // stream -> RxJS Observable of frames
stream.subscribe((frame) => draw(frame));  // plain callback; returns a stop function

const store = stream.toStore([0, 0, 0]);   // latest frame as a changing value
store.subscribe((frame) => {});            // Svelte store contract
useSyncExternalStore(store.subscribe, store.get);   // React
```

A store runs its stream only while something is subscribed, and releases the
source when the last listener leaves.

## API

| Call | What it does |
|---|---|
| `NdStream.fromArray(data, cell)` | Bounded stream over stored, row-major data |
| `NdStream.from(source, cell)` | Live stream from a sync or async iterable, or a function returning one |
| `NdStream.fromObservable(source, cell)` | Live stream from anything with `subscribe` |
| `NdStream.spec(cell)` | Shape-only stream for checking a pipeline |
| `NdStream.stack(streams)`, `NdStream.latest(streams)` | Array of streams to one stream with a new axis |
| `unstack(axis)`, `share()` | One stream to an array of streams; one source for many consumers |
| `map`, `zipWith`, `add`, `sub`, `mul`, `div` | Elementwise; cells broadcast; right side is a stream or a number |
| `lift(rank, outShape, f)` | Map a rank-`rank` cell function over all outer axes |
| `reduce`, `sum`, `mean`, `std`, `min`, `max`, `index` | Work along one cell axis |
| `window(size, step)` | Sliding windows: moves time into the cell |
| `scan(stateShape, init, f)` | Running state along the stream axis |
| `take(n)`, `skip(n)` | Cut the stream axis |
| `toArray()`, `for await`, `chunks()`, `subscribe(fn)` | Get data out |
| `toObservable()`, `toStore(initial)` | Hand frames to reactive libraries and UI frameworks |

Axis numbers count from the stream axis, so the first cell axis is 1.

## Limits

- Values are `Float64Array`; evaluation is async and pull-based. No WebGPU or
  worker support.
- A source built from a one-shot iterator can be consumed once; `share()` it
  to read it from several places.
- `latest` yields a number of frames that depends on timing, so its result is
  always treated as unbounded; use `take(n)` before `toArray()`.
- `fromObservable` buffers without limit if frames arrive faster than they are
  consumed.
- There is no adapter for the TC39 Signals proposal, which no runtime ships
  yet; `toStore` covers the frameworks that exist today.
- A compile-time shape error reads as "Expected N arguments": the missing
  argument's label carries the reason.
- Deeply nested or very long shape tuples can hit TypeScript's recursion limit.
- No handling of late or out-of-order data, and no alignment by timestamp.

## Tests

```bash
bun install
```

```bash
bun test
```

```bash
bun run typecheck
```

`tests/types.ts` holds the compile-time shape checks; it is only type-checked,
never run.
