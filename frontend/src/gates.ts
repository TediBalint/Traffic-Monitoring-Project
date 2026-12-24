import type { TrackingLog } from "./trackingLog";

export type Point = [number, number];

/** A line across the road. Its two sides are called 1 and 2; direction 1 means driving towards side 1. */
export interface Gate {
  id: string;
  name: string;
  from: Point;
  to: Point;
  /** What the user calls driving towards side 1 and side 2. */
  directions: [string, string];
}

export interface Crossing {
  gate: string;
  vehicle: number;
  frame: number;
  /** 0 when driving towards side 1, 1 towards side 2. */
  direction: 0 | 1;
}

/**
 * A waiting vehicle's box shakes a little, which can push its middle back and forth over a gate. Crossing back only
 * counts if the vehicle got further away from the gate than this share of its own size.
 */
const SHAKE = 0.1;

/** Twice the area between gate and point: positive on side 1, negative on side 2. */
export function sideOf(from: Point, to: Point, x: number, y: number): number {
  return (to[0] - from[0]) * (y - from[1]) - (to[1] - from[1]) * (x - from[0]);
}

/** Every time the middle of a vehicle's box crosses the gate, in order per vehicle. */
export function findCrossings(log: TrackingLog, gate: Gate): Crossing[] {
  const { from, to } = gate;
  const length = Math.hypot(to[0] - from[0], to[1] - from[1]);
  const crossings: Crossing[] = [];
  if (length === 0) return crossings;

  for (let vehicle = 0; vehicle < log.ids.length; vehicle++) {
    const start = log.start[vehicle];
    const firstOfVehicle = crossings.length;
    let side = sideOf(from, to, log.x[start], log.y[start]);
    let furthest = Infinity;  // from the gate since the last crossing, compared with the vehicle's size
    for (let row = start + 1; row < log.start[vehicle + 1]; row++) {
      const x = log.x[row], y = log.y[row];
      const before = side;
      side = sideOf(from, to, x, y);
      if (before >= 0 !== side >= 0) {
        const share = before / (before - side);
        const hitX = log.x[row - 1] + share * (x - log.x[row - 1]);
        const hitY = log.y[row - 1] + share * (y - log.y[row - 1]);
        const along = ((hitX - from[0]) * (to[0] - from[0]) + (hitY - from[1]) * (to[1] - from[1])) / (length * length);
        if (along >= 0 && along <= 1) {
          const direction = side >= 0 ? 0 : 1;
          const last = crossings.length > firstOfVehicle ? crossings[crossings.length - 1] : undefined;
          if (last && last.direction !== direction && furthest < SHAKE) {
            crossings.pop();
            furthest = Infinity;
          } else {
            crossings.push({ gate: gate.id, vehicle, frame: log.firstFrame[vehicle] + row - start, direction });
            furthest = 0;
          }
        }
      }
      furthest = Math.max(furthest, Math.abs(side) / length / Math.sqrt(log.w[row] * log.h[row]));
    }
  }
  return crossings;
}

/** Keep a vehicle's first crossing per direction, so nobody is counted twice. */
export function countedOnce(crossings: Crossing[]): Crossing[] {
  const seen = new Set<string>();
  return crossings.filter(({ gate, vehicle, direction }) => {
    const key = `${gate} ${vehicle} ${direction}`;
    return !seen.has(key) && seen.add(key);
  });
}

export interface GateFile {
  gates: Gate[];
  factors: Record<string, number>;
}

/** Read a file made by "Save gates", or say what is wrong with it. */
export function parseGateFile(text: string): GateFile {
  const isPoint = (p: unknown) => Array.isArray(p) && p.length === 2 && p.every(Number.isFinite);
  const content = JSON.parse(text) as Partial<GateFile>;
  const valid = Array.isArray(content.gates) && content.gates.every((gate) =>
    typeof gate.id === "string" && typeof gate.name === "string" && isPoint(gate.from) && isPoint(gate.to) &&
    Array.isArray(gate.directions) && gate.directions.length === 2);
  if (!valid) throw new Error("This is not a gates file.");
  return { gates: content.gates!, factors: content.factors ?? {} };
}
