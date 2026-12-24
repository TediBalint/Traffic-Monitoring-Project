import { describe, expect, it } from "vitest";
import { toCsv } from "./files";
import { countedOnce, findCrossings, type Gate, parseGateFile } from "./gates";
import { clock, countClasses, countIntervals, findRoutes, inUnits, peakHour, total } from "./statistics";
import type { TrackingLog } from "./trackingLog";

type Path = { type: string; first?: number; points: [number, number][] };

/** A log with 20 x 20 px vehicles at 1 frame per second. */
function makeLog(paths: Path[], lastFrame?: number): TrackingLog {
  const classes = [...new Set(paths.map((path) => path.type))];
  const points = paths.flatMap((path) => path.points);
  const start = [0];
  for (const path of paths) start.push(start[start.length - 1] + path.points.length);
  const firsts = paths.map((path) => path.first ?? 0);
  return {
    width: 200, height: 200, fps: 1, classes,
    lastFrame: lastFrame ?? Math.max(...paths.map((path, i) => firsts[i] + path.points.length - 1)),
    ids: Int32Array.from(paths, (_, i) => i + 10),
    classOf: Uint8Array.from(paths, (path) => classes.indexOf(path.type)),
    firstFrame: Int32Array.from(firsts), start: Int32Array.from(start),
    x: Float32Array.from(points, (p) => p[0]), y: Float32Array.from(points, (p) => p[1]),
    w: new Float32Array(points.length).fill(20), h: new Float32Array(points.length).fill(20),
    estimated: new Uint8Array(points.length),
  };
}

const gateAt = (x: number, id = `g${x}`): Gate => ({ id, name: id, from: [x, 0], to: [x, 100], directions: ["1", "2"] });
const drive = (...xs: number[]): [number, number][] => xs.map((x) => [x, 50]);

describe("gates", () => {
  it("counts each direction apart", () => {
    const log = makeLog([{ type: "Car", points: drive(30, 60, 90) }, { type: "Car", points: drive(90, 40) }]);
    const found = findCrossings(log, gateAt(50));
    expect(found.map((c) => [c.vehicle, c.frame])).toEqual([[0, 1], [1, 1]]);
    expect(found[0].direction).not.toBe(found[1].direction);
  });
  it("ignores vehicles that pass beside the end of the gate", () => {
    expect(findCrossings(makeLog([{ type: "Car", points: [[30, 101], [70, 101]] }]), gateAt(50))).toEqual([]);
  });
  it("counts a vehicle that stops exactly on the gate once", () => {
    expect(findCrossings(makeLog([{ type: "Car", points: drive(30, 50, 50, 70) }]), gateAt(50))).toHaveLength(1);
  });
  it("ignores a waiting vehicle that shakes over the gate, but counts it when it drives on", () => {
    expect(findCrossings(makeLog([{ type: "Car", points: drive(30, 51, 49, 51, 49, 30) }]), gateAt(50))).toHaveLength(0);
    const on = findCrossings(makeLog([{ type: "Car", points: drive(30, 51, 49, 51, 90) }]), gateAt(50));
    expect(on.map((c) => c.frame)).toEqual([3]);
  });
  it("sees a real turn back as one crossing per direction, and repeats only once", () => {
    const all = findCrossings(makeLog([{ type: "Car", points: drive(30, 90, 30, 90) }]), gateAt(50));
    expect(all).toHaveLength(3);
    expect(countedOnce(all)).toHaveLength(2);
  });
  it("refuses other files", () => {
    expect(() => parseGateFile('{"gates":[{"id":"a"}]}')).toThrow("not a gates file");
    expect(parseGateFile(JSON.stringify({ gates: [gateAt(1)], factors: { Bus: 2 } })).factors.Bus).toBe(2);
  });
});

describe("statistics", () => {
  it("adds up classes and units", () => {
    const log = makeLog([{ type: "Car", points: drive(30, 90) }, { type: "Bus", points: drive(30, 90) }]);
    const counts = countClasses(log, findCrossings(log, gateAt(50)));
    expect(counts).toEqual([1, 1]);
    expect(inUnits(counts, [1, 2.5])).toBe(3.5);
  });
  it("follows the clock and keeps empty intervals", () => {
    const paths = [{ type: "Car", points: drive(30, 90) }, { type: "Car", first: 1900, points: drive(30, 90) }];
    const log = makeLog(paths);
    const intervals = countIntervals(log, findCrossings(log, gateAt(50)), 10 * 3600 - 10, 900);
    expect(intervals.map((i) => [clock(i.start), total(i.counts)])).toEqual(
      [["09:45:00", 1], ["10:00:00", 0], ["10:15:00", 0], ["10:30:00", 1]]);
  });
  it("finds the busiest full hour, or none in a short video", () => {
    const paths = [100, 5000, 5100, 8000].map((first) => ({ type: "Car", first, points: drive(30, 90) }));
    const log = makeLog(paths, 9000);
    expect(peakHour(log, findCrossings(log, gateAt(50)), 0)).toEqual({ start: 4500, counts: [3] });
    expect(peakHour(makeLog(paths.slice(0, 1)), [], 0)).toBeUndefined();
  });
  it("uses the first and last gate as route", () => {
    const log = makeLog([
      { type: "Car", points: drive(30, 60, 90, 130) }, { type: "Car", points: drive(130, 90, 60, 30) },
      { type: "Car", points: drive(30, 60) }, { type: "Car", points: drive(30, 60, 30) },
    ]);
    const gates = [gateAt(50, "a"), gateAt(80, "b"), gateAt(100, "c")];
    const { counts, single } = findRoutes(log, gates, gates.flatMap((gate) => findCrossings(log, gate)));
    expect(counts.map((row) => row.map(total))).toEqual([[1, 0, 1], [0, 0, 0], [1, 0, 0]]);
    expect(single.map(total)).toEqual([1, 0, 0]);
  });
  it("shows time over midnight", () => expect(clock(86400 + 61.9)).toBe("00:01:01"));
});

it("writes CSV for Hungarian Excel", () => {
  expect(toCsv([["a;b", 'say "x"', 1.5]])).toBe('\uFEFF"a;b";"say ""x""";1,5\r\n');
});
