from dataclasses import dataclass, field
from typing import Optional
import math
import cv2 
from Models import Gate
import csv
    
class GateHandler:

    min_point_diff: float = 10

    def __init__(self):
        self.gates: dict[int, Gate] = {}
        self.pending_point: Optional[tuple[int, int]] = None
        self.selected_gate_id: Optional[int] = None

    def left_click(self, point: tuple[int, int]):
        gate = self.get_gate_at_point(point)
        if gate is not None:
            self._unselect_gate()

            gate.is_selected = True
            self.selected_gate_id = gate.gate_id
            return

        if self.pending_point is None:
            self.pending_point = point
        elif math.dist(self.pending_point, point) > self.min_point_diff:
            gate = Gate(self.pending_point, point)
            self.gates[gate.gate_id] = gate
            self.pending_point = None

    def right_click(self, point: tuple[int, int]):
        if self.pending_point is not None:
            self.pending_point = None

        gate = self.get_gate_at_point(point)
        if gate:
            del self.gates[gate.gate_id]
            if self.selected_gate_id == gate.gate_id:
                self.selected_gate_id = None

    def middle_click(self, point: tuple[int, int]):
        gate = self.get_gate_at_point(point)
        if gate is not None:
            gate.is_entry = not gate.is_entry
        else:
            self._unselect_gate()            

    def get_gate_at_point(self, point: tuple[int, int]) -> Optional[Gate]:
        for gate in self.gates.values():
            if gate.is_clicked(point):
                return gate
        return None

    def draw_gates(self, frame):
        for gate in self.gates.values():
            gate.draw(frame)

        if self.pending_point is not None:
            cv2.circle(frame, self.pending_point, 5, (0, 255, 255), -1)

        return frame
    
    def save_gates(self, file_path):
        with open(file_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "gate_id", "label",
                "x1", "y1", "x2", "y2",
                "is_entry",
            ])

            for gate in self.gates.values():
               gate.to_csv(writer)

    def load_gates(self, file_path):
        gates = {}
        with open(file_path, "r", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                gate = Gate.from_csv(row)
                gates[gate.gate_id] = gate

        self.gates = gates

    def _unselect_gate(self):
        if self.selected_gate_id is not None:
            prev_gate = self.gates.get(self.selected_gate_id)
            if prev_gate:
                prev_gate.is_selected = False