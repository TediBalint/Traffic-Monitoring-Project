from dataclasses import dataclass

class BasicConfig:
    FPS = 30
    VIDEO_PATH = "./data/data.mov"
    MODEL_PATH = "./data/models/yolo11m.pt"
    START_TIME_SEC = int(2.5 * 60 * 60)
    CV2RENDER = False

@dataclass(frozen=True)
class FrameHandlerConfig:
    tracker: str = "bytetrack.yaml"
    imgsz: int = 1280
    conf: float = 0.2
    frame_size: tuple[int, int] = (1280, 720)

@dataclass(frozen=True)
class GateConfig:
    entry_color: tuple[int, int, int] = (255, 0, 0)
    exit_color: tuple[int, int, int] = (0, 255, 0)
    selected_color: tuple[int, int, int] = (255, 255, 0)
    thickness: int = 2
    font_thickness: int = 2
    font_scale: float = 1.0

@dataclass(frozen=True)
class TrackerConfig:
    max_diff_threshold: float = 100.0