"""Exercise real Tk controls on the local GPU without displaying a window."""

import tkinter as tk

import numpy as np

from live import Preview
from metrics import OUT, save

root = tk.Tk()
root.withdraw()
app = Preview(root)
app.size.set("128")
app.spp.set("4")
app.reset()
root.update_idletasks()
print("Size", root.winfo_reqwidth(), root.winfo_reqheight())
app.step()
app.view.set("Independent weight")
app.redraw()
assert app.weight_rgb.shape == (128, 128, 3)
app.view.set("Current frame")
app.redraw()
app.view.set("Progressive")
model = app.renderer
app.move_light()
app.step()
assert app.renderer is model and app.last["state"] == "dynamic" and app.count == 1
app.toggle()
assert not app.running
app.restart()
assert app.renderer is None and app.running
app.mode.set("Physics cache")
app.reset()
app.use_weights.invoke()
app.step()
assert app.pretrained
app.use_weights.invoke()
for name in [
    "Path tracing",
    "Standard cache",
    "Corrected cache",
    "Physics cache",
    "Preview + ReSTIR DI",
    "Fixed spatial filter",
    "Incident cache",
    "Sobol path tracing",
    "Research preview",
]:
    app.mode.set(name)
    app.room.set("Glossy")
    app.reset()
    app.step()
    app.step()
    assert np.isfinite(app.image).all()
    print(name, app.last["total_ms"])
for _ in range(62):
    app.step()
save(OUT / "research" / "live-check", app.image.astype(np.float32))
app.export()
print(app.notice.cget("text"))
root.destroy()
