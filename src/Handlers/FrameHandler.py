import cv2
import time
from ultralytics import YOLO
from .BoxHandler import BoxHandler
from .GateHandler import GateHandler
from Models import FrameHandlerConfig
import numpy as np

class FrameHandler:
    def __init__(self, capture: cv2.VideoCapture, model: YOLO, 
                 config: FrameHandlerConfig, box_handler: BoxHandler,
                 gate_handler: GateHandler, render = True):
        self.capture = capture
        self.model = model
        self.config = config
        self.box_handler = box_handler
        self.gate_handler = gate_handler
        self.render = render

        self.frame_id = 0
        self.start_time = time.time()
        self.curr_fps = 0
        self.frame_count = 0

        self.render_trajectory = False

    def handle_frame(self):
        ret, frame = self.capture.read()
        if not ret:
            return None
        
        self.frame_id = int(self.capture.get(cv2.CAP_PROP_POS_FRAMES))
        display = cv2.resize(frame, self.config.frame_size)

        results = self._get_results(frame)
        if results.boxes.id is None:
            display = cv2.resize(frame, self.config.frame_size)        
        else:
            for box in results.boxes:
                self.box_handler.handle_box(box, frame, self.frame_id)
            display = cv2.resize(frame, self.config.frame_size)
        self._handle_fps(display)
        display = self.gate_handler.draw_gates(display)
        if self.render_trajectory:
            self.draw_all_paths(display)

        if self.render:
            cv2.imshow("Demo", display)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                return None

        return display
    
    def _get_results(self, frame):
        return self.model.track(
            frame,
            persist=True,
            verbose=False,
            tracker=self.config.tracker,
            imgsz=self.config.imgsz,
            conf=self.config.conf
        )[0]


    def draw_all_paths(self, frame):
        for tracked_obj in self.box_handler.tracker.objects.values():
            positions = tracked_obj.position_history
            if len(positions) < 2 or not self.box_handler.tracker.has_moved(tracked_obj.track_id):
                continue

            points = (np.array(
                [pos.int_pos for pos in positions],
                dtype=np.int32
            ))

            cv2.polylines(
                frame,
                [points],
                isClosed=False,
                color=(255, 0, 0),
                thickness=1
        )

    def _handle_fps(self, frame):
        self.frame_count += 1
        elapsed = time.time() - self.start_time
        if elapsed >= 1.0:
            self.curr_fps = self.frame_count / elapsed
            self.frame_count = 0
            self.start_time = time.time()

        cv2.putText(
            img=frame,
            text=f"FPS: {self.curr_fps:.2f}",
            org=(20, 40),
            fontFace=cv2.FONT_HERSHEY_SIMPLEX,
            fontScale=1,
            color=(0, 0, 255),
            thickness=2
        )
