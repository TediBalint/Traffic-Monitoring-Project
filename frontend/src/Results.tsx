import { type ReactNode, useMemo, useState } from "react";
import { countUntil } from "./drawing";
import { download, toCsv } from "./files";
import type { Crossing, Gate } from "./gates";
import type { Player } from "./player";
import { usePlayer } from "./PlayerControls";
import { clock, countClasses, countIntervals, type Counts, findRoutes, inUnits, peakHour, total } from "./statistics";
import type { TrackingLog } from "./trackingLog";

interface Props {
  log: TrackingLog;
  gates: Gate[];
  /** Every crossing per gate id, for the routes. */
  passed: Map<string, Crossing[]>;
  /** One crossing per vehicle and direction, for the counts. */
  counted: Map<string, Crossing[]>;
  factors: number[];
  startTime: number;
  selectedGate?: string;
  onSelectGate: (id: string) => void;
  player: Player;
  onSelectVehicle: (vehicle: number) => void;
}

const TABS = ["Per gate", "Over time", "Routes", "Crossings"] as const;
const INTERVALS = [5, 15, 30, 60];
const LISTED = 100;

const number = (value: number) => value.toLocaleString("en", { maximumFractionDigits: 1 });
const rounded = (value: number) => Math.round(value * 100) / 100;

export function Results(props: Props) {
  const { log, gates, passed, counted, factors, startTime, selectedGate, onSelectGate } = props;
  const [tab, setTab] = useState<(typeof TABS)[number]>("Per gate");
  const [minutes, setMinutes] = useState(15);
  const [direction, setDirection] = useState("both");
  const gate = gates.find(({ id }) => id === selectedGate) ?? gates[0];

  const routes = useMemo(() => findRoutes(log, gates, [...passed.values()].flat()), [log, gates, passed]);
  if (!gates.length) return <section><h2>Results</h2><p className="muted">Draw a gate to see counts.</p></section>;

  const cells = (counts: Counts) => [...counts, total(counts), rounded(inUnits(counts, factors))];
  const header = [...log.classes, "Total", "PCU"];
  const towards = (item: Gate, i: number) => counted.get(item.id)!.filter((crossing) => crossing.direction === i);

  const save = () => {
    const files: Record<(typeof TABS)[number], () => [string, (string | number)[][]]> = {
      "Per gate": () => ["counts per gate.csv", [["Gate", "Direction", ...header], ...gates.flatMap((item) =>
        item.directions.map((name, i) => [item.name, name, ...cells(countClasses(log, towards(item, i)))]))]],
      "Over time": () => [`counts per ${minutes} minutes.csv`, [["Gate", "Direction", "From", "To", ...header], ...gates.flatMap((item) =>
        item.directions.flatMap((name, i) => countIntervals(log, towards(item, i), startTime, minutes * 60).map(({ start, counts }) =>
          [item.name, name, clock(start), clock(start + minutes * 60), ...cells(counts)])))]],
      Routes: () => ["routes.csv", [["From gate", "To gate", ...header], ...gates.flatMap((from, i) => [
        ...gates.map((to, j) => [from.name, to.name, ...cells(routes.counts[i][j])]),
        [from.name, "(only this gate)", ...cells(routes.single[i])]])]],
      Crossings: () => ["crossings.csv", [["Gate", "Direction", "Time", "Frame", "Vehicle ID", "Class"], ...gates.flatMap((item) =>
        counted.get(item.id)!.map(({ vehicle, frame, direction: i }) =>
          [item.name, item.directions[i], clock(startTime + frame / log.fps), frame, log.ids[vehicle], log.classes[log.classOf[vehicle]]]))]],
    };
    const [name, rows] = files[tab]();
    download(name, toCsv(rows), "text/csv");
  };

  const gateChoice = <label>Gate <select value={gate.id} onChange={(event) => onSelectGate(event.target.value)}>
    {gates.map(({ id, name }) => <option key={id} value={id}>{name}</option>)}
  </select></label>;

  return (
    <section>
      <div className="tabs">
        {TABS.map((name) => <button key={name} aria-pressed={tab === name} onClick={() => setTab(name)}>{name}</button>)}
        <button className="push" onClick={save}>Download CSV (all gates)</button>
      </div>

      {tab === "Per gate" && <div className="scroll"><table>
        <thead><tr><th className="text">Gate</th><th className="text">Direction</th>{header.map((name) => <th key={name}>{name}</th>)}<th className="text">Peak hour</th></tr></thead>
        <tbody>
          {gates.flatMap((item) => [...item.directions.map((name, i) => ({ name, i, crossings: towards(item, i) })),
            { name: "both", i: 2, crossings: counted.get(item.id)! }].map(({ name, i, crossings }) => {
            const peak = peakHour(log, crossings, startTime);
            return (
              <tr key={item.id + i} className={`link ${i === 2 ? "sum" : ""}`} onClick={() => onSelectGate(item.id)}>
                <td className="text">{i === 0 ? item.name : ""}</td><td className="text">{name}</td>
                {cells(countClasses(log, crossings)).map((value, k) => <td key={k}>{number(value)}</td>)}
                <td className="text">{peak && total(peak.counts) ? `${clock(peak.start).slice(0, 5)}–${clock(peak.start + 3600).slice(0, 5)}: ${number(total(peak.counts))}` : "–"}</td>
              </tr>
            );
          }))}
        </tbody>
      </table></div>}

      {tab === "Over time" && (() => {
        const crossings = direction === "both" ? counted.get(gate.id)! : towards(gate, Number(direction));
        const intervals = countIntervals(log, crossings, startTime, minutes * 60);
        const most = Math.max(...intervals.map(({ counts }) => total(counts)), 1);
        return <>
          <div className="row">
            {gateChoice}
            <label>Direction <select value={direction} onChange={(event) => setDirection(event.target.value)}>
              <option value="both">both</option>{gate.directions.map((name, i) => <option key={i} value={i}>{name}</option>)}
            </select></label>
            <label>Every <select value={minutes} onChange={(event) => setMinutes(Number(event.target.value))}>
              {INTERVALS.map((value) => <option key={value} value={value}>{value} minutes</option>)}
            </select></label>
          </div>
          <div className="scroll"><table>
            <thead><tr><th className="text">From</th>{header.map((name) => <th key={name}>{name}</th>)}<th style={{ width: "25%" }} /></tr></thead>
            <tbody>
              {intervals.map(({ start, counts }) => (
                <tr key={start}>
                  <td className="text">{clock(start).slice(0, 5)}</td>
                  {cells(counts).map((value, i) => <td key={i}>{number(value)}</td>)}
                  <td><div style={{ height: 10, width: `${(100 * total(counts)) / most}%`, background: "#257de0" }} /></td>
                </tr>
              ))}
              <tr className="sum"><td className="text">Total</td>{cells(countClasses(log, crossings)).map((value, i) => <td key={i}>{number(value)}</td>)}<td /></tr>
            </tbody>
          </table></div>
        </>;
      })()}

      {tab === "Routes" && <>
        <p className="muted">Vehicles by the first gate they crossed (rows) and the last one (columns). The same gate twice means they turned back. The CSV also splits this by class.</p>
        <div className="scroll"><table>
          <thead><tr><th className="text">From \ to</th>{gates.map(({ id, name }) => <th key={id}>{name}</th>)}<th>Only this gate</th></tr></thead>
          <tbody>
            {gates.map((from, i) => (
              <tr key={from.id}><td className="text">{from.name}</td>{routes.counts[i].map((counts, j) => <td key={j}>{number(total(counts))}</td>)}<td className="muted">{number(total(routes.single[i]))}</td></tr>
            ))}
          </tbody>
        </table></div>
      </>}

      {tab === "Crossings" && <CrossingList {...props} gate={gate} gateChoice={gateChoice} />}
    </section>
  );
}

/** The crossings around the current time; clicking one jumps there, to check it on the video. */
function CrossingList({ log, counted, startTime, player, onSelectVehicle, gate, gateChoice }: Props & { gate: Gate; gateChoice: ReactNode }) {
  usePlayer(player, 4);
  const crossings = counted.get(gate.id)!;
  const passed = countUntil(crossings, player.frame);
  const first = Math.max(passed - LISTED / 2, 0);
  return <>
    <div className="row">{gateChoice}<span className="muted">{number(passed)} of {number(crossings.length)} so far. Click a row to jump there.</span></div>
    <div className="scroll"><table>
      <thead><tr><th className="text">Time</th><th className="text">Direction</th><th>ID</th><th className="text">Class</th></tr></thead>
      <tbody>
        {crossings.slice(first, first + LISTED).map(({ vehicle, frame, direction }, i) => (
          <tr key={`${vehicle} ${direction}`} className={`link ${first + i === passed - 1 ? "selected" : ""}`} onClick={() => { player.pause(); player.seek(frame); onSelectVehicle(vehicle); }}>
            <td className="text">{clock(startTime + frame / log.fps)}</td><td className="text">{gate.directions[direction]}</td>
            <td>{log.ids[vehicle]}</td><td className="text">{log.classes[log.classOf[vehicle]]}</td>
          </tr>
        ))}
      </tbody>
    </table></div>
  </>;
}
