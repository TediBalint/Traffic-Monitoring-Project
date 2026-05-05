import cv2
import math
from .Tracker import Tracker

class BoxHandler:

    VALID_LABELS = ["car", "truck", "bus", "motorcycle", "person", "bicycle"]
    def __init__(self, names, tracker: Tracker):
        self.names = names
        self.tracker = tracker

    def handle_box(self, box, frame, frame_id):
        self.box = box
        if not self.set_pos():
            return False
        self.set_movement(frame_id, box.conf.item())
        self.draw(frame)
        return True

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

    def set_movement(self, frame_id, conf):
        self.tracker.track(self.track_id, frame_id, self.curr_x_scaled, self.curr_y_scaled, conf, self.label)
    
    def draw(self, frame):
        if self.tracker.is_moving(self.track_id):
            x1, y1, x2, y2 = self.bound_box

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.circle(frame, (int(self.curr_x), int(self.curr_y)), 10, color=(0, 0, 255), thickness=15)
            cv2.putText(
                img=frame,
                text=f"MOVING {self.label} ID:{self.track_id}",
                org=(x1, y1 - 10),
                fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                fontScale=0.5,
                color=(0, 255, 0),
                thickness=2,
            )
   



