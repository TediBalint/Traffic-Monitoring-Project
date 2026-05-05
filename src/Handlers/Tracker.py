from dataclasses import asdict
import pandas as pd
from Models import BoxObject, CrossingEvent, ObjectPosition, TrackerConfig, Gate, BasicConfig

class Tracker:
    def __init__(self, config: TrackerConfig, gates: dict[int, Gate]):
        self.config = config
        self.objects: dict[int, BoxObject] = {}
        self.crossing_data: list[CrossingEvent] = []
        self.gates = gates

    def track(self, track_id, frame_id, curr_x, curr_y, conf, label):
        curr_position = ObjectPosition(frame_id, curr_x, curr_y, conf)
        if track_id not in self.objects:
            self.objects[track_id] = BoxObject(track_id, curr_position, label)

        obj = self.objects[track_id]

        if obj.position_history:
            prev = obj.position_history[-1]

            last = (prev.x, prev.y)
            curr = (curr_x, curr_y)            

            for gate in self.gates.values():
                if all((self._did_cross_gate(last, curr, gate.p1, gate.p2), self._is_valid_gate(gate, obj))):
                    self.on_gate_cross(track_id, frame_id, gate)

        obj.position_history.append(curr_position)
        obj.update_min_max(curr_x, curr_y)

    def on_gate_cross(self, track_id: int, frame_id: int, gate: Gate):
        obj = self.objects[track_id]
        avg_conf = sum([pos.conf for pos in obj.position_history]) / len(obj.position_history)
        self.crossing_data.append(CrossingEvent(track_id, gate.gate_id, frame_id, frame_id / BasicConfig.FPS, obj.label, gate.label, gate.is_entry, avg_conf))
        if gate.is_entry:
            obj.entry_frame_id = frame_id
            obj.entry_gate_id = gate.gate_id
        else:
            obj.exit_frame_id = frame_id
            obj.exit_gate_id = gate.gate_id
        print(f"{obj.label} {track_id} crossed {gate.text}")

    def save_gate_crosses(self, path):
        df = pd.DataFrame([asdict(e) for e in self.crossing_data])
        df.to_csv(path, index=False)

    def has_moved(self, track_id):
        return self.objects[track_id].max_diff >= self.config.max_diff_threshold

    def _is_valid_gate(self, gate: Gate, obj: BoxObject):
        return all((obj.entry_frame_id is None or not gate.is_entry, obj.exit_frame_id is None or gate.is_entry))
    
    def _orientation(self, a, b, c):
        return (c[1]-a[1]) * (b[0]-a[0]) - (b[1]-a[1]) * (c[0]-a[0])
    
    def _did_cross_gate(self, a, b, c, d):
        return (
            self._orientation(a, c, d) * self._orientation(b, c, d) < 0 and
            self._orientation(a, b, c) * self._orientation(a, b, d) < 0
        )