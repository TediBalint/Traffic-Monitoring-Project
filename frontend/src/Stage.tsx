import { type PointerEvent, type RefObject, useEffect, useRef, useState } from "react";
import { drawScene, HANDLE, type Scene, vehiclesAt } from "./drawing";
import type { Gate, Point } from "./gates";
import type { Player } from "./player";

interface Props {
  scene: Scene;
  player: Player;
  video: RefObject<HTMLVideoElement | null>;
  hasVideo: boolean;
  drawing: boolean;
  onNewGate: (from: Point, to: Point) => void;
  onMoveGate: (gate: Gate) => void;
  onSelectGate: (id?: string) => void;
  onSelectVehicle: (vehicle?: number) => void;
}

const CLICK = 8;  // screen pixels; shorter movements are clicks

const distance = (a: Point, b: Point) => Math.hypot(a[0] - b[0], a[1] - b[1]);

function distanceToGate(gate: Gate, point: Point): number {
  const [dx, dy] = [gate.to[0] - gate.from[0], gate.to[1] - gate.from[1]];
  const along = ((point[0] - gate.from[0]) * dx + (point[1] - gate.from[1]) * dy) / (dx * dx + dy * dy || 1);
  const share = Math.min(Math.max(along, 0), 1);
  return distance(point, [gate.from[0] + share * dx, gate.from[1] + share * dy]);
}

/** The picture with everything on top of it, and drawing and moving of gates. */
export function Stage({ scene, player, video, hasVideo, drawing, onNewGate, onMoveGate, onSelectGate, onSelectVehicle }: Props) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const [draft, setDraft] = useState<{ from: Point; to: Point }>();
  const [moving, setMoving] = useState<{ gate: Gate; end: "from" | "to" }>();
  const pressed = useRef<Point>(undefined);
  const { width, height } = scene.log;

  useEffect(() => {
    const target = canvas.current!;
    const context = target.getContext("2d")!;
    const ghost: Gate[] = draft ? [{ id: "draft", name: "New gate", directions: ["1", "2"], ...draft }] : [];
    const gates = scene.gates.map((gate) => (gate.id === moving?.gate.id ? moving.gate : gate)).concat(ghost);
    const draw = () => {
      const ratio = target.width / width;
      context.setTransform(ratio, 0, 0, ratio, 0, 0);
      drawScene(context, { ...scene, gates }, player.frame, width / target.clientWidth, hasVideo ? video.current! : undefined);
    };
    const fit = () => {
      target.width = Math.round(target.clientWidth * devicePixelRatio);
      target.height = Math.round((target.width * height) / width);
      draw();
    };
    const observer = new ResizeObserver(fit);
    observer.observe(target);
    fit();
    const unsubscribe = player.subscribe(draw);
    return () => { observer.disconnect(); unsubscribe(); };
  }, [scene, player, hasVideo, draft, moving]);

  useEffect(() => {
    if (!drawing) setDraft(undefined);
  }, [drawing]);

  const unit = () => width / canvas.current!.clientWidth;
  const locate = (event: PointerEvent): Point => {
    const box = canvas.current!.getBoundingClientRect();
    const inside = (value: number, limit: number) => Math.min(Math.max(value, 0), limit);
    return [inside((event.clientX - box.left) * unit(), width), inside((event.clientY - box.top) * unit(), height)];
  };

  const onPointerDown = (event: PointerEvent) => {
    if (event.button !== 0) return;
    canvas.current!.setPointerCapture(event.pointerId);
    const point = locate(event);
    pressed.current = point;
    if (drawing) {
      if (!draft) setDraft({ from: point, to: point });
      return;
    }
    const selected = scene.gates.find((gate) => gate.id === scene.selectedGate);
    const end = selected && (["from", "to"] as const).find((name) => distance(selected[name], point) < (HANDLE + 4) * unit());
    if (selected && end) setMoving({ gate: selected, end });
  };

  const onPointerMove = (event: PointerEvent) => {
    if (draft) setDraft({ from: draft.from, to: locate(event) });
    if (moving) setMoving({ ...moving, gate: { ...moving.gate, [moving.end]: locate(event) } });
  };

  const onPointerUp = (event: PointerEvent) => {
    if (!pressed.current) return;
    const point = locate(event);
    const clicked = distance(pressed.current, point) < CLICK * unit();
    pressed.current = undefined;
    if (moving) {
      setMoving(undefined);
      if (!clicked) onMoveGate({ ...moving.gate, [moving.end]: point });
    } else if (draft) {
      // Works both by dragging and by clicking the two ends.
      if (distance(draft.from, point) >= CLICK * unit()) {
        onNewGate(draft.from, point);
        setDraft(undefined);
      }
    } else if (clicked && !drawing) {
      const gate = scene.gates.find((g) => distanceToGate(g, point) < CLICK * unit());
      const { x, y, w, h } = scene.log;
      const hits = vehiclesAt(scene.log, scene.shown, player.frame)
        .filter(({ row }) => Math.abs(point[0] - x[row]) < w[row] / 2 && Math.abs(point[1] - y[row]) < h[row] / 2)
        .sort((a, b) => w[a.row] * h[a.row] - w[b.row] * h[b.row]);
      if (gate) onSelectGate(gate.id);
      else onSelectVehicle(hits[0]?.vehicle);
    }
  };

  return (
    <div className="stage" style={{ width: `min(100%, ${(74 * width) / height}vh)`, aspectRatio: `${width} / ${height}` }}>
      <canvas ref={canvas} className={drawing ? "drawing" : ""} onPointerDown={onPointerDown} onPointerMove={onPointerMove}
        onPointerUp={onPointerUp} onPointerCancel={() => { setDraft(undefined); setMoving(undefined); }} />
    </div>
  );
}
