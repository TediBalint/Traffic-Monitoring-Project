from dataclasses import dataclass, field
import math
from .ObjectPosition import ObjectPosition
from .Configs import BasicConfig

@dataclass
class BoxObject:
    track_id: int
    first_position: ObjectPosition
    label: str
    
    entry_frame_id: int = None
    exit_frame_id: int = None
    entry_gate_id: int = None
    exit_gate_id: int = None
    
    position_history: list[ObjectPosition] = field(init=False)
    min_x: float = field(default=float('inf'), init=False)
    min_y: float = field(default=float('inf'), init=False)
    max_x: float = field(default=float('-inf'), init=False)
    max_y: float = field(default=float('-inf'), init=False)

    def __post_init__(self):
        self.position_history = [self.first_position]

    @property
    def max_diff(self):
        if any((self.min_x == float('inf'), self.min_y == float('inf'), self.max_x == float('-inf'), self.max_y == float('-inf'))):
            return 0.0
        return math.hypot(self.max_x - self.min_x, self.max_y - self.min_y)

    @property
    def entry_time_sec(self):
        return self.entry_frame_id / BasicConfig.FPS
    
    @property
    def exit_time_sec(self):
        return self.entry_frame_id / BasicConfig.FPS

    def update_min_max(self, curr_x, curr_y):
        self.min_x = min(self.min_x, curr_x)
        self.min_y = min(self.min_y, curr_y)
        self.max_x = max(self.max_x, curr_x)
        self.max_y = max(self.max_y, curr_y)