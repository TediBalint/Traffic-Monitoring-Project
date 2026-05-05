from dataclasses import dataclass

@dataclass
class ObjectPosition:
    frame_id: int
    x: float
    y: float
    conf: float

    @property
    def int_pos(self):
        return (int(self.x), int(self.y))