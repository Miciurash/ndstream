/**
 * Compile-time shape checks. This file is never run; `bun run typecheck`
 * fails if any expected type is wrong or any `@ts-expect-error` line compiles.
 */
import { NdStream } from "../src/index";

type Equal<A, B> = (<T>() => T extends A ? 1 : 2) extends <T>() => T extends B ? 1 : 2
  ? true
  : false;
function expectType<A>() {
  return <B>(_value: B, ..._same: Equal<A, B> extends true ? [] : [mismatch: never]) => {};
}

export function typeChecks(): void {
  const sensors = NdStream.spec([3]);
  expectType<NdStream<[3]>>()(sensors);

  // window moves time into the cell; reductions and index remove an axis
  const w = sensors.window(5);
  expectType<NdStream<[5, 3]>>()(w);
  expectType<NdStream<[3]>>()(w.mean(1));
  expectType<NdStream<[5]>>()(w.sum(2));
  expectType<NdStream<[3]>>()(w.index(1, 4));

  // broadcasting follows NumPy rules
  expectType<NdStream<[2, 3]>>()(NdStream.spec([2, 1]).mul(NdStream.spec([3])));
  expectType<NdStream<[3]>>()(sensors.add(NdStream.spec([])));
  expectType<NdStream<[3]>>()(sensors.add(1));

  // lift replaces the trailing `rank` axes with the output cell
  const grid = NdStream.spec([4, 3]);
  expectType<NdStream<[4]>>()(grid.lift(1, [], () => {}));
  expectType<NdStream<[4, 3, 3]>>()(grid.lift(1, [3, 3], () => {}));
  expectType<NdStream<[2]>>()(grid.lift(2, [2], () => {}));

  // scan produces its state shape
  expectType<NdStream<[2]>>()(sensors.scan([2], [0, 0], () => {}));

  // an array of streams and a stream of arrays convert into each other
  const pair = NdStream.stack([sensors, sensors]);
  expectType<NdStream<[2, 3]>>()(pair);
  expectType<NdStream<[3]>[]>()(pair.unstack());
  expectType<NdStream<[2]>[]>()(pair.unstack(2));
  expectType<NdStream<[2, 3]>>()(NdStream.latest([sensors, sensors]));
  expectType<NdStream<[number, 3]>>()(NdStream.stack([sensors] as NdStream<[3]>[]));
  expectType<NdStream<[3]>>()(sensors.share());
  expectType<NdStream<[3]>>()(NdStream.fromObservable({ subscribe: () => {} }, [3]));

  // shapes typed loosely stay loose instead of failing
  const loose: NdStream = NdStream.spec([3] as number[]);
  expectType<NdStream<number[]>>()(loose.add(sensors));

  // @ts-expect-error cell shapes [3] and [4] do not broadcast
  sensors.add(NdStream.spec([4]));
  // @ts-expect-error cell shapes [2, 3] and [2] do not broadcast
  NdStream.spec([2, 3]).mul(NdStream.spec([2]));
  // @ts-expect-error an inner axis disagrees: [2, 3] against [4, 3]
  NdStream.spec([2, 3]).add(NdStream.spec([4, 3]));
  // @ts-expect-error axis 2 does not exist on a (T, 3) stream
  sensors.sum(2);
  // @ts-expect-error axis 0 is the stream axis
  sensors.mean(0);
  // @ts-expect-error a (T, 3) stream has no axis 2 to unstack
  sensors.unstack(2);
  // @ts-expect-error a rank-2 cell does not fit inside a rank-1 frame
  sensors.lift(2, [], () => {});
}
