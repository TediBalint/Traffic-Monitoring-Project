from tkinter import Menu
from .GateEditor import GateEditor
from .FileHandling import save_data, load_gates_menu, save_gates_menu
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from .App import App

def setup_menu(app: "App"):

    

    menubar = Menu(app.root)

    file_menu = Menu(menubar, tearoff=0)
    file_menu.add_command(label="Save Crossing Data", command=save_data)
    file_menu.add_separator()
    file_menu.add_command(
        label="Save Gates (CSV)",
        command=lambda: save_gates_menu(app)
    )
    file_menu.add_command(
        label="Load Gates (CSV)",
        command=lambda: load_gates_menu(app)
    )
    file_menu.add_command(label="Exit", command=app.root.quit)
    file_menu.add_command(
        label="Edit Gates",
        command=lambda: GateEditor(app)
    )

    menubar.add_cascade(label="File", menu=file_menu)
    app.root.config(menu=menubar)

