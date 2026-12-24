import { useEffect, useMemo, useRef, useState } from "react";
import { FileButton } from "./App";
import { classColor, type Layers, type Scene } from "./drawing";
import { download } from "./files";
import { countedOnce, type Crossing, findCrossings, type Gate, parseGateFile, type Point } from "./gates";
import { drawHeatmap, heatmapGradient } from "./heatmap";
import { openVideo, Player } from "./player";
import { PlayerControls } from "./PlayerControls";
import { Results } from "./Results";
import { Stage } from "./Stage";
import { clock } from "./statistics";
import type { TrackingLog } from "./trackingLog";
import { VehiclePanel } from "./VehiclePanel";

interface Props {
  log: TrackingLog;
  name: string;
  videoFile?: File;
  onError: (message: string) => void;
}

/** What is remembered in the browser for each tracking log. */
interface Saved {
  gates: Gate[];
  factors: Record<string, number>;
  startTime: number;
  hidden: string[];
}

function loadSaved(key: string): Saved {
  const saved = JSON.parse(localStorage.getItem(key) ?? "{}") as Partial<Saved>;
  return { gates: [], factors: {}, startTime: 0, hidden: [], ...saved };
}

const LAYER_NAMES: Record<keyof Layers, string> = { heatmap: "Heatmap", boxes: "Boxes", labels: "Labels", trails: "Trails" };

export function Workspace({ log, name, videoFile, onError }: Props) {
  const storageKey = `traffic-viewer ${name} ${log.x.length}`;
  const [saved, setSaved] = useState(() => loadSaved(storageKey));
  const [layers, setLayers] = useState<Layers>({ heatmap: true, boxes: true, labels: true, trails: false });
  const [selectedGate, setSelectedGate] = useState<string>();
  const [selectedVehicle, setSelectedVehicle] = useState<number>();
  const [drawing, setDrawing] = useState(false);
  const [hasVideo, setHasVideo] = useState(false);
  const video = useRef<HTMLVideoElement>(null);
  const player = useMemo(() => new Player(log.fps, log.lastFrame), [log]);
  const { gates, factors, startTime, hidden } = saved;
  const change = (changes: Partial<Saved>) => setSaved((before) => ({ ...before, ...changes }));

  useEffect(() => localStorage.setItem(storageKey, JSON.stringify(saved)), [storageKey, saved]);
  useEffect(() => () => player.stop(), [player]);

  useEffect(() => {
    if (!videoFile) return;
    let current = true;
    const element = video.current!;
    player.stop();
    setHasVideo(false);
    onError("");
    openVideo(element, videoFile).then((firstTime) => {
      if (!current) return;
      player.attach(element, firstTime);
      setHasVideo(true);
      setLayers((before) => ({ ...before, heatmap: false }));
      if (log.lastFrame / log.fps > element.duration + 1) onError("This video is shorter than the tracking log. Is it the right one?");
      else if (Math.abs(element.videoWidth / element.videoHeight - log.width / log.height) > 0.01) onError("This video has another shape than the one that was tracked. Is it the right one?");
    }, (problem: Error) => current && onError(problem.message));
    return () => { current = false; };
  }, [videoFile, player]);

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") setDrawing(false);
      if ((event.target as HTMLElement).closest("input:not([type=range]):not([type=checkbox]), select, button")) return;
      const step = event.shiftKey ? 5 * log.fps : 1;
      if (event.key === " ") player.playing ? player.pause() : player.play();
      else if (event.key === "ArrowRight") player.seek(player.frame + step);
      else if (event.key === "ArrowLeft") player.seek(player.frame - step);
      else return;
      event.preventDefault();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [player, log]);

  const shown = useMemo(() => log.classes.map((type) => !hidden.includes(type)), [log, hidden]);
  const heatmap = useMemo(() => (layers.heatmap ? drawHeatmap(log, shown) : undefined), [log, shown, layers.heatmap]);

  // Searching millions of positions takes a moment, so a gate is only searched again after it moved.
  const known = useRef(new Map<string, Crossing[]>());
  const passed = useMemo(() => new Map(gates.map((gate) => {
    const key = JSON.stringify([gate.id, gate.from, gate.to]);
    if (!known.current.has(key)) known.current.set(key, findCrossings(log, gate));
    return [gate.id, known.current.get(key)!.filter(({ vehicle }) => shown[log.classOf[vehicle]])];
  })), [log, gates, shown]);
  const counted = useMemo(() => new Map([...passed].map(([id, crossings]) =>
    [id, countedOnce(crossings).sort((a, b) => a.frame - b.frame)])), [passed]);

  const scene = useMemo((): Scene => ({ log, layers, shown, heatmap, gates, crossings: counted, selectedGate, selectedVehicle }),
    [log, layers, shown, heatmap, gates, counted, selectedGate, selectedVehicle]);

  const addGate = (from: Point, to: Point) => {
    let number = gates.length + 1;
    while (gates.some((gate) => gate.name === `Gate ${number}`)) number++;
    const gate: Gate = { id: crypto.randomUUID(), name: `Gate ${number}`, from, to, directions: ["1", "2"] };
    change({ gates: [...gates, gate] });
    setSelectedGate(gate.id);
  };
  const replaceGate = (gate: Gate) => change({ gates: gates.map((old) => (old.id === gate.id ? gate : old)) });
  const loadGates = async (file: File) => {
    try {
      change(parseGateFile(await file.text()));
      onError("");
    } catch (problem) {
      onError(`Could not read ${file.name}: ${(problem as Error).message}`);
    }
  };

  const gate = gates.find(({ id }) => id === selectedGate);
  const factorList = log.classes.map((type) => factors[type] ?? 1);
  return (
    <div className="workspace">
      <video ref={video} muted playsInline />
      <main>
        <section>
          <Stage scene={scene} player={player} video={video} hasVideo={hasVideo} drawing={drawing} onNewGate={addGate}
            onMoveGate={replaceGate} onSelectGate={setSelectedGate} onSelectVehicle={setSelectedVehicle} />
          <PlayerControls player={player} startTime={startTime} />
          <div className="row">
            <strong>Show</strong>
            {(Object.keys(LAYER_NAMES) as (keyof Layers)[]).map((layer) => (
              <label key={layer}>
                <input type="checkbox" checked={layers[layer]} onChange={(event) => setLayers({ ...layers, [layer]: event.target.checked })} /> {LAYER_NAMES[layer]}
              </label>
            ))}
            {heatmap && <span className="row push muted">1 <span className="legend" style={{ background: heatmapGradient }} /> {heatmap.most.toLocaleString("en")} vehicles</span>}
          </div>
        </section>
        <Results log={log} gates={gates} passed={passed} counted={counted} factors={factorList} startTime={startTime}
          selectedGate={selectedGate} onSelectGate={setSelectedGate} player={player} onSelectVehicle={setSelectedVehicle} />
      </main>

      <aside>
        <section>
          <h2>Gates</h2>
          <div className="row">
            <button className={drawing ? "active" : ""} onClick={() => setDrawing(!drawing)}>{drawing ? "Stop drawing" : "Draw gates"}</button>
            <button disabled={!gates.length} onClick={() => download("gates.json", JSON.stringify({ gates, factors }, null, 2), "application/json")}>Save gates</button>
            <FileButton text="Load gates" accept=".json" onFile={loadGates} />
          </div>
          {drawing && <p className="muted">Drag across a road, or click both ends. Press Esc when done.</p>}
          {!gates.length && !drawing && <p className="muted">No gates yet.</p>}
          <table>
            <tbody>
              {gates.map((item) => (
                <tr key={item.id} className={`link ${item.id === selectedGate ? "selected" : ""}`} onClick={() => setSelectedGate(item.id)}>
                  <td className="text">{item.name}</td>
                  <td>{counted.get(item.id)!.length.toLocaleString("en")}</td>
                </tr>
              ))}
            </tbody>
          </table>
          {gate && <>
            <label className="field">Name <input className="name" value={gate.name} onChange={(e) => replaceGate({ ...gate, name: e.target.value })} /></label>
            {gate.directions.map((direction, i) => (
              <label className="field" key={i}>Towards side {i + 1} <input className="name" value={direction} onChange={(e) =>
                replaceGate({ ...gate, directions: gate.directions.with(i, e.target.value) as [string, string] })} /></label>
            ))}
            <p className="muted">Drag the round ends to move it.</p>
            <button onClick={() => { change({ gates: gates.filter(({ id }) => id !== gate.id) }); setSelectedGate(undefined); }}>Delete {gate.name}</button>
          </>}
        </section>

        <section>
          <h2>Classes</h2>
          <table>
            <thead><tr><th className="text">Show and count</th><th title="Passenger car units: how many cars one vehicle counts as">PCU factor</th></tr></thead>
            <tbody>
              {log.classes.map((type, i) => (
                <tr key={type}>
                  <td className="text"><label>
                    <input type="checkbox" checked={shown[i]} onChange={() => change({ hidden: shown[i] ? [...hidden, type] : hidden.filter((other) => other !== type) })} />{" "}
                    <span className="swatch" style={{ background: classColor(i) }} />{type}
                  </label></td>
                  <td><input className="factor" type="number" min="0" step="0.1" aria-label={`PCU factor of ${type}`} value={factorList[i]}
                    onChange={(event) => change({ factors: { ...factors, [type]: Math.max(event.target.valueAsNumber || 0, 0) } })} /></td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="muted">PCU is egységjármű. Fill in the factors of the standard you use.</p>
        </section>

        <section>
          <h2>Recording</h2>
          <label className="field">Starts at <input type="time" step="1" value={clock(startTime)} onChange={(event) => {
            const [hours, minutes, seconds = 0] = event.target.value.split(":").map(Number);
            if (event.target.value) change({ startTime: hours * 3600 + minutes * 60 + seconds });
          }} /></label>
          <p className="muted">Clock time of the first frame. Intervals follow the clock.</p>
        </section>

        <VehiclePanel log={log} shown={shown} player={player} gates={gates} counted={counted} startTime={startTime}
          selected={selectedVehicle} onSelect={setSelectedVehicle} />
      </aside>
    </div>
  );
}
