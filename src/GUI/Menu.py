from tkinter import Menu, filedialog, messagebox
from .GateEditor import GateEditor
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from .App import App

def setup_menu(app: "App"):

    def save_data():
        file_path = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv")]
        )

        if file_path:
            try:
                app.frame_handler.box_handler.tracker.save_gate_crosses(file_path)
                messagebox.showinfo("Success", f"Saved to {file_path}")
            except Exception as e:
                messagebox.showerror("Error", str(e))

    menubar = Menu(app.root)

    file_menu = Menu(menubar, tearoff=0)
    file_menu.add_command(label="Save Crossing Data", command=save_data)
    file_menu.add_separator()
    file_menu.add_command(label="Exit", command=app.root.quit)
    file_menu.add_command(
        label="Edit Gates",
        command=lambda: GateEditor(app)
    )

    menubar.add_cascade(label="File", menu=file_menu)
    app.root.config(menu=menubar)