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
        frame, box_render_data = self._read_and_process_frame(include_render_data=True)
        if frame is None:
            return None

        display = self._render_frame(frame, box_render_data)

        if self.render:
            cv2.imshow("Demo", display)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                return None

        return display

    def process_frame_only(self):
        frame, _ = self._read_and_process_frame(include_render_data=False)
        return frame is not None

    def _read_and_process_frame(self, include_render_data: bool):
        ret, frame = self.capture.read()
        if not ret:
            return None, None

        self.frame_id = int(self.capture.get(cv2.CAP_PROP_POS_FRAMES))
        results = self._get_results(frame)
        box_render_data = self._process_results(results, frame=frame, include_render_data=include_render_data)
        return frame, box_render_data

    def _process_results(self, results, frame=None, include_render_data: bool = True):
        box_render_data = []
        if results.boxes.id is None:
            return box_render_data

        for box in results.boxes:
            render_data = self.box_handler.process_box(
                box,
                self.frame_id,
                frame=frame,
                include_render_data=include_render_data,
            )
            if include_render_data and render_data is not None:
                box_render_data.append(render_data)

        return box_render_data

    def _render_frame(self, frame, box_render_data):
        render_source = frame.copy()
        for render_data in box_render_data:
            self.box_handler.draw(render_source, render_data)

        display = cv2.resize(render_source, self.config.frame_size)
        self._handle_fps(display)
        display = self.gate_handler.draw_gates(display)
        if self.render_trajectory:
            self.draw_all_paths(display)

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
