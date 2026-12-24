import { useEffect, useReducer } from "react";
import type { Player } from "./player";
import { clock } from "./statistics";

const SPEEDS = [0.25, 0.5, 1, 2, 4, 8, 16];

/** Re-render on player changes, at most a few times per second; the picture itself is drawn on every frame. */
export function usePlayer(player: Player, perSecond: number): void {
  const [, render] = useReducer((count: number) => count + 1, 0);
  useEffect(() => {
    let timer: number | undefined;
    const unsubscribe = player.subscribe(() => {
      timer ??= window.setTimeout(() => { timer = undefined; render(); }, 1000 / perSecond);
    });
    return () => { unsubscribe(); clearTimeout(timer); };
  }, [player, perSecond]);
}

export function PlayerControls({ player, startTime }: { player: Player; startTime: number }) {
  usePlayer(player, 15);
  const time = (frame: number) => clock(startTime + frame / player.fps);
  return (
    <div className="row">
      <button onClick={() => (player.playing ? player.pause() : player.play())}>{player.playing ? "Pause" : "Play"}</button>
      <button aria-label="Previous frame" title="Previous frame (left arrow; with Shift: 5 seconds)" onClick={() => player.seek(player.frame - 1)}>◀</button>
      <button aria-label="Next frame" title="Next frame (right arrow; with Shift: 5 seconds)" onClick={() => player.seek(player.frame + 1)}>▶</button>
      <input type="range" aria-label="Time" min={0} max={player.lastFrame} value={player.frame} onChange={(event) => player.seek(event.target.valueAsNumber)} />
      <span className="clock">{time(player.frame)} / {time(player.lastFrame)}</span>
      <span className="clock muted">frame {player.frame}</span>
      <label>Speed <select value={player.speed} onChange={(event) => player.setSpeed(Number(event.target.value))}>
        {SPEEDS.map((speed) => <option key={speed} value={speed}>{speed}x</option>)}
      </select></label>
    </div>
  );
}
