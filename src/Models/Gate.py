from dataclasses import dataclass, field
from .Configs import GateConfig
import math
import cv2

@dataclass
class Gate:
    p1: tuple[int, int]
    p2: tuple[int, int]
    label: str = "Gate"
    gate_id: int = field(init=False)
    is_entry: bool = True
    is_selected: bool = False
    config: GateConfig = field(default_factory=GateConfig)

    _id_counter = 0

    @property
    def color(self):
        if self.is_selected:
            return self.config.selected_color
        elif self.is_entry:
            return self.config.entry_color
        return self.config.exit_color
    
    @property
    def text(self):
        return f"{self.label}#{self.gate_id}"
    
    def __post_init__(self):
        self.gate_id = Gate._id_counter
        Gate._id_counter += 1

    def draw(self, frame):
        cv2.line(frame, self.p1, self.p2, self.color, self.config.thickness)
        font = cv2.FONT_HERSHEY_SIMPLEX
        (text_w, text_h), _ = cv2.getTextSize(self.text, font, self.config.font_scale, self.config.thickness)
        org = self._get_text_origin(self.p1, self.p2, text_w, text_h)

        if org:
            cv2.putText(frame, self.text, org, cv2.FONT_HERSHEY_SIMPLEX, self.config.font_scale, self.color, self.config.thickness, cv2.LINE_AA)

    def _get_text_origin(self, p1, p2, text_w, text_h, padding=10):
        x1, y1 = p1
        x2, y2 = p2

        dx, dy = x2 - x1, y2 - y1
        length = math.hypot(dx, dy)
        
        if length == 0:
            return None
        mid_x, mid_y = (x1 + x2) / 2, (y1 + y2) / 2
        norm_x, norm_y = -dy / length, dx / length
        if norm_y > 0 or (norm_y == 0 and norm_x < 0):
            norm_x *= -1
            norm_y *= -1
        offset = abs(norm_x * text_w / 2) + abs(norm_y * text_h / 2) + padding
        center_x = mid_x + norm_x * offset
        center_y = mid_y + norm_y * offset
        return (int(center_x - text_w / 2), int(center_y + text_h / 2))
    
    def _distance_to_point(self, point: tuple[int, int]) -> float:
        x, y = point
        x1, y1 = self.p1
        x2, y2 = self.p2

        dx = x2 - x1
        dy = y2 - y1

        t = max(0, min(1, ((x - x1) * dx + (y - y1) * dy) / (dx * dx + dy * dy)))

        proj_x = x1 + t * dx
        proj_y = y1 + t * dy

        return math.dist(point, (proj_x, proj_y))

    def is_clicked(self, point: tuple[int, int], threshold: int = 10) -> bool:
        return self._distance_to_point(point) <= threshold

    def to_csv(self, writer):
        writer.writerow([
            self.gate_id,
            self.label,
            self.p1[0], self.p1[1],
            self.p2[0], self.p2[1],
            self.is_entry
        ])
    
    @staticmethod
    def from_csv(row):
        gate = Gate(
            p1=(int(row["x1"]), int(row["y1"])),
            p2=(int(row["x2"]), int(row["y2"])),
            label=row["label"],
            is_entry=row["is_entry"] == "True",
        )
        gate.gate_id = int(row["gate_id"])
        return gate