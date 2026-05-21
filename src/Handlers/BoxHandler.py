import cv2
from .Tracker import Tracker
from dataclasses import dataclass


@dataclass(frozen=True)
class BoxRenderData:
    bound_box: tuple[int, int, int, int]
    center: tuple[float, float]
    track_id: int
    label: str
    is_moving: bool
    classification: str | None = None

class BoxHandler:

    VALID_LABELS = ["car", "truck", "bus", "motorcycle", "person", "bicycle"]
    def __init__(self, names, tracker: Tracker, classifier=None):
        self.names = names
        self.tracker = tracker
        self.classifier = classifier

    def process_box(self, box, frame_id, frame=None, include_render_data: bool = True):
        self.box = box
        if not self.set_pos():
            return None
        self.tracker.track(self.track_id, frame_id, self.curr_x_scaled, self.curr_y_scaled, box.conf.item(), self.label)
        if not include_render_data:
            return None
        
        is_moving = self.tracker.has_moved(self.track_id)
        classification = None
        
        if is_moving and self.classifier is not None and frame is not None:
            crop = self._crop_box(frame)
            if crop is not None:
                classification = self._classify_crop(crop)
        
        return BoxRenderData(
            bound_box=self.bound_box,
            center=(self.curr_x, self.curr_y),
            track_id=self.track_id,
            label=self.label,
            is_moving=is_moving,
            classification=classification,
        )

    def set_pos(self):
        cls = int(self.box.cls[0])
        self.label = self.names[cls]

        if self.label not in self.VALID_LABELS:
            return False

        self.track_id = int(self.box.id[0])

        x1, y1, x2, y2 = map(int, self.box.xyxy[0])

        self.curr_x = (x1 + x2) / 2
        self.curr_y = (y1 + y2) / 2

        self.curr_x_scaled = self.curr_x * 1280 / 1920
        self.curr_y_scaled = self.curr_y * 720 / 1080

        self.bound_box = (x1, y1, x2, y2)

        return True        
    
    def _crop_box(self, frame):
        x1, y1, x2, y2 = self.bound_box
        if x1 < 0 or y1 < 0 or x2 > frame.shape[1] or y2 > frame.shape[0]:
            return None
        return frame[y1:y2, x1:x2]
    
    def _classify_crop(self, crop):
        try:
            result = self.classifier(crop)
            return str(result) if result is not None else None
        except Exception:
            return None
    
    def draw(self, frame, render_data: BoxRenderData):
        if not render_data.is_moving:
            return

        x1, y1, x2, y2 = render_data.bound_box
        curr_x, curr_y = render_data.center

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.circle(frame, (int(curr_x), int(curr_y)), 10, color=(0, 0, 255), thickness=15)
        
        label_text = f"MOVING {render_data.label} ID:{render_data.track_id}"
        if render_data.classification is not None:
            label_text += f" [{render_data.classification}]"
        
        cv2.putText(
            img=frame,
            text=label_text,
            org=(x1, y1 - 10),
            fontFace=cv2.FONT_HERSHEY_SIMPLEX,
            fontScale=0.5,
            color=(0, 255, 0),
            thickness=2,
        )
    


   



