/**
 * One function, run on stored history and on a live feed.
 *
 *     bun run examples/anomaly.ts
 */
import { NdStream, ShapeError } from "../src/index";

/** How unusual is the newest reading, compared with the last 5? */
function zscore(x: NdStream<[3]>): NdStream<[3]> {
  const w = x.window(5); // (T, 3) -> (T', 5, 3)
  return w.index(1, 4).sub(w.mean(1)).div(w.std(1).add(1e-9));
}

/** Pretend sensor readings: three sensors per frame. */
const reading = (t: number): number[] => [0, 1, 2].map((s) => ((t * 7 + s * 13) % 17) / 17);

/** Pretend live source: one reading every few milliseconds, forever. */
async function* sensorFeed(): AsyncGenerator<number[]> {
  for (let t = 0; ; t++) {
    await new Promise((resolve) => setTimeout(resolve, 5));
    yield reading(t);
  }
}

// 1. Check the pipeline before any data exists.
console.log("pipeline shape:", zscore(NdStream.spec([3])).toString());

// 2. Stored history.
const history = Array.from({ length: 1000 }, (_, t) => reading(t)).flat();
console.log("history:", (await zscore(NdStream.fromArray(history, [3])).toArray()).shape);

// 3. Live feed: same function, frames arrive one by one.
let i = 0;
for await (const frame of zscore(NdStream.from(sensorFeed(), [3])).take(3)) {
  console.log(`live frame ${i++}:`, [...frame].map((v) => v.toFixed(2)).join(" "));
}

// 4. A shape bug does not compile when shapes are literal:
//      zscore(NdStream.spec([3])).mul(NdStream.spec([4]));
//    and it throws at build time when shapes are only known at run time.
const fromConfig: NdStream = NdStream.spec([4] as number[]);
try {
  (zscore(NdStream.spec([3])) as NdStream).mul(fromConfig);
} catch (error) {
  if (error instanceof ShapeError) console.log("caught before running:", error.message);
}
