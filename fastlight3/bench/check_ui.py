"""Exercise the real FastLight Tk controls without showing a window."""
import tkinter as tk
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

def check():
    from live import Preview
    import metrics
    root=tk.Tk()
    root.withdraw()
    original=metrics.OUT
    try:
        with TemporaryDirectory() as path:
            metrics.OUT=Path(path)
            app=Preview(root,fastlight3=True)
            app.size.set("128")
            app.spp.set("8")
            app.room.set("Hidden light")
            app.reset()
            app.step()
            assert app.last["state"]=="hidden" and app.last["geometry"]
            assert app.renderer.previous is None and app.last["history"]==1
            app.view.set("Progressive")
            app.change_view()
            app.step()
            app.step()
            assert app.last["history"]==2 and app.count==2
            np.testing.assert_array_equal(app.image,app.current)
            app.export()
            p=next((metrics.OUT/"captures").glob("*.npy"))
            np.testing.assert_array_equal(np.load(p),app.current)
            app.room.set("Diffuse")
            app.reset()
            app.step()
            previous=app.renderer
            app.move_light()
            app.step()
            assert app.renderer is previous and app.last["state"]=="dynamic"
            assert app.last["history"]==1
            for name in ("FastLight 3 raw","Research preview","FastLight 3","Path tracing"):
                app.mode.set(name)
                app.spp.set("2")
                app.reset()
                app.step()
                assert np.isfinite(app.image).all()
                if name.startswith("FastLight 3"):
                    assert app.spp.get()=="8"
                    assert app.last["raw"]==name.endswith("raw")
            print("Tk render, display, export, light switch and method selection passed")
    finally:
        metrics.OUT=original
        root.destroy()

if __name__=="__main__":
    check()
