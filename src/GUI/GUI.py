import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
from Handlers import FrameHandler
from Handlers import GateHandler
import cv2


class GUI:
    def __init__(self, capture, frame_handler: FrameHandler, gate_handler: GateHandler):
        self.root = tk.Tk()
        self.root.title("Traffic Analyzer")

        self.capture = capture
        self.frame_handler = frame_handler
        self.gate_handler = gate_handler

        self.setup_menu()

        self.video_label = tk.Label(self.root)
        self.video_label.pack()

        self.video_label.bind("<Button-1>", self.on_click)
        self.video_label.bind("<Button-2>", self.on_middle_click)
        self.video_label.bind("<Button-3>", self.on_right_click)
        self.video_label.bind("<KeyPress-q>", self.exit_app)
        self.video_label.focus_set()




    def setup_menu(self):
        """Creates the top menu bar."""
        menubar = tk.Menu(self.root)

        # Create 'File' dropdown
        file_menu = tk.Menu(menubar, tearoff=0)
        file_menu.add_command(label="Save Crossing Data", command=self.save_data)
        file_menu.add_separator()
        file_menu.add_command(label="Exit", command=self.root.quit)

        # Attach 'File' to the main menubar
        menubar.add_cascade(label="File", menu=file_menu)

        # Configure the root to use this menubar
        self.root.config(menu=menubar)

    def save_data(self):
        """Logic to trigger your CSV saving."""
        # 1. Ask the user where to save the file
        file_path = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv")],
            title="Save Data"
        )
        
        if file_path:
            try:
                self.frame_handler.box_handler.tracker.save_gate_crosses(file_path)                
                messagebox.showinfo("Success", f"Data saved to {file_path}")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to save: {e}")


    def on_click(self, event):
        self.gate_handler.left_click((event.x, event.y))
    
    def on_middle_click(self, event):
        self.gate_handler.middle_click((event.x, event.y))

    def on_right_click(self, event):
        self.gate_handler.right_click((event.x, event.y))

    def exit_app(self, event):
        self.root.destroy()

    def update_frame(self):
        frame = self.frame_handler.handle_frame()

        if frame is None:
            self.capture.release()
            cv2.destroyAllWindows()
            self.root.quit()
            return
        
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(frame_rgb)
        imgtk = ImageTk.PhotoImage(image=img)
        self.video_label.imgtk = imgtk
        self.video_label.configure(image=imgtk)
        self.root.after(10, self.update_frame)

    def run(self):
        self.update_frame()
        self.root.mainloop()