from dataclasses import dataclass

@dataclass
class ObjectPosition:
    frame_id: int
    x: int
    y: int
    conf: float