import type { TrackingLog } from "./trackingLog";

const CELL = 2;  // video pixels
const COLORS = [[70, 20, 110], [200, 50, 70], [250, 150, 30], [255, 250, 170]];

export interface Heatmap {
  image: HTMLCanvasElement;
  /** Most vehicles that passed one spot. */
  most: number;
}

export const heatmapGradient = `linear-gradient(to right, ${COLORS.map((color) => `rgb(${color})`).join(", ")})`;

/** Count how many vehicles passed each spot. A vehicle counts once per spot, so waiting does not add up. */
export function countVisits(log: TrackingLog, shown: boolean[]): { visits: Int32Array; columns: number; rows: number } {
  const columns = Math.ceil(log.width / CELL), rows = Math.ceil(log.height / CELL);
  const visits = new Int32Array(columns * rows);
  const lastVisitor = new Int32Array(columns * rows).fill(-1);
  for (let vehicle = 0; vehicle < log.ids.length; vehicle++) {
    if (!shown[log.classOf[vehicle]]) continue;
    let fromX = -1, fromY = -1;
    for (let row = log.start[vehicle]; row < log.start[vehicle + 1]; row++) {
      const toX = Math.floor(log.x[row] / CELL), toY = Math.floor(log.y[row] / CELL);
      if (toX === fromX && toY === fromY) continue;
      const steps = fromX < 0 ? 1 : Math.max(Math.abs(toX - fromX), Math.abs(toY - fromY));
      for (let step = 1; step <= steps; step++) {
        const x = fromX < 0 ? toX : Math.round(fromX + ((toX - fromX) * step) / steps);
        const y = fromY < 0 ? toY : Math.round(fromY + ((toY - fromY) * step) / steps);
        for (let j = Math.max(y - 1, 0); j <= Math.min(y + 1, rows - 1); j++) {
          for (let i = Math.max(x - 1, 0); i <= Math.min(x + 1, columns - 1); i++) {
            const cell = j * columns + i;
            if (lastVisitor[cell] === vehicle) continue;
            lastVisitor[cell] = vehicle;
            visits[cell]++;
          }
        }
      }
      fromX = toX;
      fromY = toY;
    }
  }
  return { visits, columns, rows };
}

/** Colours are on a logarithmic scale, so rare paths stay visible next to the busy lanes. */
export function drawHeatmap(log: TrackingLog, shown: boolean[]): Heatmap {
  const { visits, columns, rows } = countVisits(log, shown);
  const most = visits.reduce((a, b) => Math.max(a, b), 0);
  const image = document.createElement("canvas");
  image.width = columns;
  image.height = rows;
  const context = image.getContext("2d")!;
  const pixels = context.createImageData(columns, rows);
  for (let cell = 0; cell < visits.length; cell++) {
    if (!visits[cell]) continue;
    const position = most > 1 ? (Math.log(visits[cell]) / Math.log(most)) * (COLORS.length - 1) : 0;
    const index = Math.min(Math.floor(position), COLORS.length - 2);
    for (let c = 0; c < 3; c++) {
      pixels.data[4 * cell + c] = COLORS[index][c] + (COLORS[index + 1][c] - COLORS[index][c]) * (position - index);
    }
    pixels.data[4 * cell + 3] = 215;
  }
  context.putImageData(pixels, 0, 0);
  return { image, most };
}
