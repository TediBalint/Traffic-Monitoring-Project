import cv2
from PIL import Image, ImageTk
import tkinter as tk
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .App import App


def add_seekbar(app: "App"):
    app.seek_bar = tk.Scale(
        app.root,
        from_=0,
        to=int(app.capture.get(cv2.CAP_PROP_FRAME_COUNT)),
        orient="horizontal",
        length=600,
        command=lambda value: on_seek(app, value),
    )

    app.seek_bar.pack()


def add_buttons(app: "App"):
    control_frame = tk.Frame(app.root)
    control_frame.pack()

    tk.Button(control_frame, text="<< 5s", command=lambda: skip_seconds(app, -5)).pack(
        side="left", padx=5
    )
    toggle_btn = tk.Button(control_frame, text="Pause")
    toggle_btn.config(command=lambda: toggle(app, toggle_btn))
    toggle_btn.pack(side="left", padx=5)
    tk.Button(control_frame, text="5s >>", command=lambda: skip_seconds(app, 5)).pack(
        side="left", padx=5
    )
    tk.Button(
        control_frame, text="Trajetories", command=lambda: toggle_trajectories(app)
    ).pack(side="left", padx=5)


def update_frame(app: "App"):
    frame = app.frame_handler.handle_frame()

    current_frame = int(app.capture.get(cv2.CAP_PROP_POS_FRAMES))
    if not app.is_seeking and current_frame % 10 == 0:
        app.seek_bar.set(current_frame)

    if frame is None:
        app.capture.release()
        cv2.destroyAllWindows()
        app.root.quit()
        return

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(frame_rgb)
    imgtk = ImageTk.PhotoImage(image=img)

    app.video_label.imgtk = imgtk
    app.video_label.configure(image=imgtk)
    if app.is_paused:
        return
    app.root.after(10, lambda: update_frame(app))


def toggle_trajectories(app: "App"):
    app.frame_handler.render_trajectory = not app.frame_handler.render_trajectory


def toggle(app: "App", btn: tk.Button):
    app.is_paused = not app.is_paused
    if not app.is_paused:
        update_frame(app)
    btn.config(text="Play" if app.is_paused else "Pause")


def on_seek(app: "App", value):
    app.is_seeking = True
    app.capture.set(cv2.CAP_PROP_POS_FRAMES, int(float(value)))
    if app.is_paused:
        update_frame(app)
    app.is_seeking = False

def skip_seconds(app: "App", seconds: int):
    fps = app.capture.get(cv2.CAP_PROP_FPS)

    current_frame = int(app.capture.get(cv2.CAP_PROP_POS_FRAMES))
    target_frame = current_frame + int(seconds * fps)
    target_frame = max(
        0,
        min(target_frame, int(app.capture.get(cv2.CAP_PROP_FRAME_COUNT)) - 1)
    )

    app.capture.set(cv2.CAP_PROP_POS_FRAMES, target_frame)

    app.seek_bar.set(target_frame)

    if app.is_paused:
        update_frame(app)