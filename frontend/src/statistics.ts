import type { Crossing, Gate } from "./gates";
import type { TrackingLog } from "./trackingLog";

const HOUR = 3600;
const QUARTER = 900;

/** Vehicles per class, in the order of log.classes. */
export type Counts = number[];

export const total = (counts: Counts) => counts.reduce((sum, count) => sum + count, 0);

/** Total after multiplying every class by its passenger car factor (egységjármű-szorzó). */
export const inUnits = (counts: Counts, factors: number[]) => counts.reduce((sum, count, i) => sum + count * factors[i], 0);

export function countClasses(log: TrackingLog, crossings: Crossing[]): Counts {
  const counts = new Array<number>(log.classes.length).fill(0);
  for (const { vehicle } of crossings) counts[log.classOf[vehicle]]++;
  return counts;
}

export interface Interval {
  /** Seconds since midnight. */
  start: number;
  counts: Counts;
}

/** Counts per block of time. Blocks follow the clock (10:00, 10:15), so the first and last can be shorter. */
export function countIntervals(log: TrackingLog, crossings: Crossing[], startTime: number, seconds: number): Interval[] {
  const first = Math.floor(startTime / seconds);
  const last = Math.floor((startTime + log.lastFrame / log.fps) / seconds);
  const intervals = Array.from({ length: last - first + 1 }, (_, i): Interval =>
    ({ start: (first + i) * seconds, counts: new Array<number>(log.classes.length).fill(0) }));
  for (const { vehicle, frame } of crossings) {
    intervals[Math.floor((startTime + frame / log.fps) / seconds) - first].counts[log.classOf[vehicle]]++;
  }
  return intervals;
}

/** The four quarters of an hour in a row with the most vehicles. Undefined if the video has no four full quarters. */
export function peakHour(log: TrackingLog, crossings: Crossing[], startTime: number): Interval | undefined {
  const end = startTime + (log.lastFrame + 1) / log.fps;
  const quarters = countIntervals(log, crossings, startTime, QUARTER)
    .filter(({ start }) => start >= startTime && start + QUARTER <= end);
  let best: Interval | undefined;
  for (let i = 0; i + HOUR / QUARTER <= quarters.length; i++) {
    const hour = quarters.slice(i, i + HOUR / QUARTER);
    const counts = log.classes.map((_, k) => total(hour.map((quarter) => quarter.counts[k])));
    if (!best || total(counts) > total(best.counts)) best = { start: quarters[i].start, counts };
  }
  return best;
}

export interface Routes {
  /** counts[i][j]: vehicles whose first gate is i and last gate is j. On the diagonal: turned back at the same gate. */
  counts: Counts[][];
  /** Vehicles that crossed only this gate, once. */
  single: Counts[];
}

/** Where vehicles came from and went to, using the first and the last gate they crossed. */
export function findRoutes(log: TrackingLog, gates: Gate[], crossings: Crossing[]): Routes {
  const empty = () => new Array<number>(log.classes.length).fill(0);
  const index = new Map(gates.map((gate, i) => [gate.id, i]));
  const routes: Routes = { counts: gates.map(() => gates.map(empty)), single: gates.map(empty) };
  const perVehicle = new Map<number, { first: Crossing; last: Crossing }>();
  for (const crossing of crossings) {
    const known = perVehicle.get(crossing.vehicle);
    if (!known) perVehicle.set(crossing.vehicle, { first: crossing, last: crossing });
    else if (crossing.frame < known.first.frame) known.first = crossing;
    else if (crossing.frame >= known.last.frame) known.last = crossing;
  }
  for (const [vehicle, { first, last }] of perVehicle) {
    const from = index.get(first.gate)!, to = index.get(last.gate)!;
    (first === last ? routes.single[from] : routes.counts[from][to])[log.classOf[vehicle]]++;
  }
  return routes;
}

/** Seconds since midnight as 14:05:09; continues at 00:00:00 after midnight. */
export function clock(seconds: number): string {
  const whole = Math.floor(seconds) % (24 * HOUR);
  return [whole / HOUR, (whole / 60) % 60, whole % 60].map((part) => String(Math.floor(part)).padStart(2, "0")).join(":");
}
