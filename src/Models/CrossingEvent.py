from dataclasses import dataclass

@dataclass
class CrossingEvent:
    track_id: int
    framed_id: int
    time: float
    label: str
    gate_label: str
    is_entry: bool
    conf: float