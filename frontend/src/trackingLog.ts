import { parquetMetadataAsync, parquetRead } from "hyparquet";

const CLASS_ORDER = ["Car", "Van", "Light Truck", "Heavy Vehicle", "Bus", "Motorcycle", "Bicycle", "Pedestrian", "Animal"];

/**
 * All trajectories of one video. Positions are stored in one long row of numbers per property, vehicle after vehicle,
 * because six hours of video is millions of positions. Vehicles are referred to by their index, not by their ID.
 */
export interface TrackingLog {
  width: number;
  height: number;
  fps: number;
  lastFrame: number;
  classes: string[];
  ids: Int32Array;
  classOf: Uint8Array;
  firstFrame: Int32Array;
  /** Vehicle v has the rows from start[v] up to start[v + 1], one per frame. */
  start: Int32Array;
  /** Middle of the box, in video pixels. */
  x: Float32Array;
  y: Float32Array;
  w: Float32Array;
  h: Float32Array;
  /** 1 where the vehicle was hidden and its position is an estimate. */
  estimated: Uint8Array;
}

/** Row of a vehicle at a frame, or -1 when it is not in view then. */
export function rowAt(log: TrackingLog, vehicle: number, frame: number): number {
  const row = log.start[vehicle] + frame - log.firstFrame[vehicle];
  return row >= log.start[vehicle] && row < log.start[vehicle + 1] ? row : -1;
}

export function lastFrameOf(log: TrackingLog, vehicle: number): number {
  return log.firstFrame[vehicle] + log.start[vehicle + 1] - log.start[vehicle] - 1;
}

export async function readTrackingLog(blob: Blob): Promise<TrackingLog> {
  const file = { byteLength: blob.size, slice: (from: number, to?: number) => blob.slice(from, to).arrayBuffer() };
  const metadata = await parquetMetadataAsync(file);
  const text = metadata.key_value_metadata?.find((entry) => entry.key === "tracking_log")?.value;
  if (!text) throw new Error("This Parquet file is not a tracking log. Create it with pipeline.build_tracks.");
  const about = JSON.parse(text) as { width: number; height: number; fps: number; point_below_centre: number };

  const rows = Number(metadata.num_rows);
  const readColumn = (name: string, store: (value: unknown, row: number) => void) =>
    parquetRead({
      file, metadata, columns: [name],
      onChunk: ({ columnData, rowStart }) => {
        for (let i = 0; i < columnData.length; i++) store(columnData[i], rowStart + i);
      },
    });
  const readNumbers = async <T extends Float32Array | Int32Array | Uint8Array>(name: string, target: T): Promise<T> => {
    await readColumn(name, (value, row) => { target[row] = Number(value); });
    return target;
  };

  const x = await readNumbers("x", new Float32Array(rows));
  const y = await readNumbers("y", new Float32Array(rows));
  const w = await readNumbers("w", new Float32Array(rows));
  const h = await readNumbers("h", new Float32Array(rows));
  const estimated = await readNumbers("estimated", new Uint8Array(rows));
  const frames = await readNumbers("frame", new Int32Array(rows));
  const idPerRow = await readNumbers("track_id", new Int32Array(rows));
  const found: string[] = [];
  const classPerRow = new Uint8Array(rows);
  await readColumn("type", (value, row) => {
    let index = found.indexOf(value as string);
    if (index < 0) index = found.push(value as string) - 1;
    classPerRow[row] = index;
  });
  for (let row = 0; row < rows; row++) y[row] -= about.point_below_centre * h[row];

  const starts: number[] = [];
  let lastFrame = 0;
  for (let row = 0; row < rows; row++) {
    if (row === 0 || idPerRow[row] !== idPerRow[row - 1]) starts.push(row);
    else if (frames[row] !== frames[row - 1] + 1) throw new Error(`Vehicle ${idPerRow[row]} has a gap after frame ${frames[row - 1]}.`);
    if (frames[row] > lastFrame) lastFrame = frames[row];
  }
  const ids = Int32Array.from(starts, (row) => idPerRow[row]);
  if (new Set(ids).size !== ids.length) throw new Error("The rows of some vehicles are not next to each other.");

  const rank = (name: string) => (CLASS_ORDER.includes(name) ? CLASS_ORDER.indexOf(name) : CLASS_ORDER.length);
  const classes = [...found].sort((a, b) => rank(a) - rank(b) || a.localeCompare(b));
  return {
    width: about.width, height: about.height, fps: about.fps, lastFrame, classes, ids,
    classOf: Uint8Array.from(starts, (row) => classes.indexOf(found[classPerRow[row]])),
    firstFrame: Int32Array.from(starts, (row) => frames[row]),
    start: Int32Array.from([...starts, rows]),
    x, y, w, h, estimated,
  };
}
