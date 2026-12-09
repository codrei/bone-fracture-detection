# Desktop tester (tkinter)

`bone_fracture_app.py` lets you pick an X-ray (or open your own), move the confidence
threshold, and see the model's boxes drawn over the image. It shows the measured recall
in the side panel and says plainly that it is a screening aid, not for diagnosis.

```
conda activate bone-fracture
python desktop/bone_fracture_app.py
```

It looks for the model at `prepared/deployment/` or `prepared/runs/bench_YOLO11n/weights/best.pt`
(included in this repo). Plain `tk`/`Canvas` drawing, no ttk. `theme.py` and `widgets.py` hold
the shared styling; `_bridge.py` passes results from the worker thread back to the Tk main thread
through a queue (Tk is not thread-safe).
