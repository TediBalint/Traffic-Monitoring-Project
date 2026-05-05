from dataclasses import dataclass

@dataclass
class CrossingEvent:
    track_id: int
    gate_id: int
    frame_id: int
    time: float
    label: str
    gate_label: str
    is_entry: bool
    conf: float