import cv2
from PIL import Image, ImageTk
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from .App import App

def update_frame(app: "App"):
    frame = app.frame_handler.handle_frame()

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

    app.root.after(10, lambda: update_frame(app))