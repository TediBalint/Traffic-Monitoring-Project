import { type Crossing, type Gate, sideOf } from "./gates";
import type { Heatmap } from "./heatmap";
import { rowAt, type TrackingLog } from "./trackingLog";

const CLASS_COLORS = ["#4aa3ff", "#ffb000", "#2fd0a5", "#ff6b5e", "#d58bff", "#ffffff", "#f7f35a", "#ff8ad0", "#b0b0b0"];
const GATE = "#ff7a1a", SELECTED = "#ffffff";
const TRAIL_SECONDS = 3;
const FLASH_FRAMES = 10;
export const HANDLE = 7;

export const classColor = (index: number) => CLASS_COLORS[index % CLASS_COLORS.length];

export interface Layers {
  heatmap: boolean;
  boxes: boolean;
  labels: boolean;
  trails: boolean;
}

export interface Scene {
  log: TrackingLog;
  layers: Layers;
  shown: boolean[];
  heatmap?: Heatmap;
  gates: Gate[];
  /** Counted crossings per gate id, in order of time. */
  crossings: Map<string, Crossing[]>;
  selectedGate?: string;
  selectedVehicle?: number;
}

/** Number of crossings up to and including this frame. */
export function countUntil(crossings: Crossing[], frame: number): number {
  let low = 0, high = crossings.length;
  while (low < high) {
    const middle = (low + high) >> 1;
    if (crossings[middle].frame <= frame) low = middle + 1;
    else high = middle;
  }
  return low;
}

export function vehiclesAt(log: TrackingLog, shown: boolean[], frame: number): { vehicle: number; row: number }[] {
  const found = [];
  for (let vehicle = 0; vehicle < log.ids.length; vehicle++) {
    const row = rowAt(log, vehicle, frame);
    if (row >= 0 && shown[log.classOf[vehicle]]) found.push({ vehicle, row });
  }
  return found;
}

/** Draw one frame. The context is in video pixels; `unit` is the size of one screen pixel in those. */
export function drawScene(context: CanvasRenderingContext2D, scene: Scene, frame: number, unit: number, video?: HTMLVideoElement): void {
  const { log, layers } = scene;
  if (video) context.drawImage(video, 0, 0, log.width, log.height);
  else {
    context.fillStyle = "#1c1c1c";
    context.fillRect(0, 0, log.width, log.height);
  }
  if (layers.heatmap && scene.heatmap) context.drawImage(scene.heatmap.image, 0, 0, log.width, log.height);

  context.font = `${12 * unit}px system-ui, sans-serif`;
  context.textBaseline = "middle";
  for (const { vehicle, row } of vehiclesAt(log, scene.shown, frame)) {
    const color = classColor(log.classOf[vehicle]);
    if (layers.trails) drawPath(context, log, Math.max(row - TRAIL_SECONDS * log.fps, log.start[vehicle]), row, color, 2 * unit);
    const left = log.x[row] - log.w[row] / 2, top = log.y[row] - log.h[row] / 2;
    if (layers.boxes) {
      context.strokeStyle = color;
      context.lineWidth = (vehicle === scene.selectedVehicle ? 4 : 2) * unit;
      context.setLineDash(log.estimated[row] ? [5 * unit, 4 * unit] : []);
      context.strokeRect(left, top, log.w[row], log.h[row]);
      context.setLineDash([]);
      context.fillStyle = color;
      circle(context, log.x[row], log.y[row], 2.5 * unit);
    }
    if (layers.labels) drawLabel(context, `${log.ids[vehicle]} ${log.classes[log.classOf[vehicle]]}`, left, Math.max(top - 8 * unit, 8 * unit), unit, color, "#000");
  }
  if (scene.selectedVehicle !== undefined) {
    const vehicle = scene.selectedVehicle;
    drawPath(context, log, log.start[vehicle], log.start[vehicle + 1] - 1, SELECTED, 3 * unit);
  }
  for (const gate of scene.gates) {
    drawGate(context, gate, unit, gate.id === scene.selectedGate, scene.crossings.get(gate.id) ?? [], frame);
  }
}

function drawPath(context: CanvasRenderingContext2D, log: TrackingLog, from: number, to: number, color: string, width: number): void {
  context.beginPath();
  context.moveTo(log.x[from], log.y[from]);
  for (let row = from + 1; row <= to; row++) context.lineTo(log.x[row], log.y[row]);
  context.strokeStyle = color;
  context.lineWidth = width;
  context.stroke();
}

function drawGate(context: CanvasRenderingContext2D, gate: Gate, unit: number, selected: boolean, crossings: Crossing[], frame: number): void {
  const { from, to } = gate;
  const passed = countUntil(crossings, frame);
  const flash = passed > countUntil(crossings, frame - FLASH_FRAMES);
  for (const [color, width] of [["#000", 6], [selected ? SELECTED : GATE, flash ? 8 : 3]] as const) {
    context.strokeStyle = color;
    context.lineWidth = width * unit;
    context.beginPath();
    context.moveTo(...from);
    context.lineTo(...to);
    context.stroke();
  }
  context.fillStyle = selected ? SELECTED : GATE;
  if (selected) for (const [x, y] of [from, to]) circle(context, x, y, HANDLE * unit);

  const length = Math.hypot(to[0] - from[0], to[1] - from[1]) || 1;
  const middle = [(from[0] + to[0]) / 2, (from[1] + to[1]) / 2];
  const across = [-(to[1] - from[1]) / length, (to[0] - from[0]) / length];
  const positive = sideOf(from, to, middle[0] + across[0], middle[1] + across[1]) > 0 ? 1 : -1;
  gate.directions.forEach((name, i) => {
    const distance = 16 * unit * positive * (i === 0 ? 1 : -1);
    const x = middle[0] + across[0] * distance, y = middle[1] + across[1] * distance;
    const width = context.measureText(name).width;
    // Move the text further out when the gate is steep, so it does not cover the line.
    drawLabel(context, name, x - (across[0] * distance > 0 ? 0 : width * Math.abs(across[0])) - (width / 2) * Math.abs(across[1]), y, unit, "#000", "#fff");
  });
  const top = from[1] < to[1] ? from : to;
  drawLabel(context, `${gate.name}: ${passed}`, top[0] + 6 * unit, Math.max(top[1] - 14 * unit, 9 * unit), unit, selected ? SELECTED : GATE, "#000");
}

function drawLabel(context: CanvasRenderingContext2D, text: string, x: number, y: number, unit: number, background: string, color: string): void {
  context.fillStyle = background;
  context.fillRect(x - 3 * unit, y - 8 * unit, context.measureText(text).width + 6 * unit, 16 * unit);
  context.fillStyle = color;
  context.fillText(text, x, y);
}

function circle(context: CanvasRenderingContext2D, x: number, y: number, radius: number): void {
  context.beginPath();
  context.arc(x, y, radius, 0, 2 * Math.PI);
  context.fill();
}
