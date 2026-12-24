import { vehiclesAt } from "./drawing";
import type { Crossing, Gate } from "./gates";
import type { Player } from "./player";
import { usePlayer } from "./PlayerControls";
import { clock } from "./statistics";
import { lastFrameOf, rowAt, type TrackingLog } from "./trackingLog";

interface Props {
  log: TrackingLog;
  shown: boolean[];
  player: Player;
  gates: Gate[];
  counted: Map<string, Crossing[]>;
  startTime: number;
  selected?: number;
  onSelect: (vehicle?: number) => void;
}

/** The vehicles in the current frame, and everything known about the selected one. */
export function VehiclePanel({ log, shown, player, gates, counted, startTime, selected, onSelect }: Props) {
  usePlayer(player, 4);
  const time = (frame: number) => clock(startTime + frame / log.fps);
  const size = (row: number) => `${Math.round(log.w[row])} × ${Math.round(log.h[row])}`;
  const find = (text: string) => {
    const vehicle = log.ids.indexOf(Number(text));
    if (text.trim() === "" || vehicle < 0) return;
    onSelect(vehicle);
    player.seek(log.firstFrame[vehicle]);
  };

  return (
    <section>
      <h2>Vehicles</h2>
      <label className="field">Find ID <input className="name" inputMode="numeric" placeholder="ID, then Enter"
        onKeyDown={(event) => event.key === "Enter" && find(event.currentTarget.value)} /></label>
      {selected !== undefined && (() => {
        const row = rowAt(log, selected, player.frame);
        const crossed = gates
          .flatMap((gate) => counted.get(gate.id)!.filter(({ vehicle }) => vehicle === selected).map((crossing) => ({ ...crossing, gate })))
          .sort((a, b) => a.frame - b.frame);
        return (
          <table>
            <tbody>
              <tr><td className="text">Selected</td><td><strong>{log.ids[selected]} {log.classes[log.classOf[selected]]}</strong></td></tr>
              <tr><td className="text">In view</td><td>{time(log.firstFrame[selected])} – {time(lastFrameOf(log, selected))}</td></tr>
              <tr><td className="text">Size now, px</td><td>{row < 0 ? "not in view" : size(row)}</td></tr>
              <tr><td className="text">Position now</td><td>{row < 0 ? "–" : `${Math.round(log.x[row])}, ${Math.round(log.y[row])}${log.estimated[row] ? " (estimated)" : ""}`}</td></tr>
              {crossed.map(({ gate, frame, direction }) => (
                <tr key={gate.id + direction} className="link" onClick={() => player.seek(frame)}>
                  <td className="text">{gate.name} → {gate.directions[direction]}</td><td>{time(frame)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        );
      })()}
      <h2 style={{ marginTop: 12 }}>In view now</h2>
      <div className="scroll">
        <table>
          <thead><tr><th>ID</th><th className="text">Class</th><th>Size, px</th><th className="text" /></tr></thead>
          <tbody>
            {vehiclesAt(log, shown, player.frame).map(({ vehicle, row }) => (
              <tr key={vehicle} className={`link ${vehicle === selected ? "selected" : ""}`} onClick={() => onSelect(vehicle)}>
                <td>{log.ids[vehicle]}</td><td className="text">{log.classes[log.classOf[vehicle]]}</td><td>{size(row)}</td>
                <td className="text muted">{log.estimated[row] ? "hidden" : ""}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}
