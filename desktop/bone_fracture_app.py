"""Fracture Review - desktop client for the YOLO11n bone fracture detector.

Layout follows a reading-room convention rather than a form layout: the
radiograph occupies the centre at the largest size the window allows, study
controls sit left, findings right, and a persistent status strip carries the
model identity and operating point. Nothing competes with the image.

Run:  python bone_fracture_app.py
"""
import json
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog

sys.path.insert(0, str(Path(__file__).resolve().parent))

from PIL import Image, ImageTk
from theme import (INK_900, INK_850, INK_800, INK_750, LINE, LINE_HI, TXT_HI,
                   TXT_MID, TXT_LO, ACCENT, FINDING, TRUTH, WARN, Type,
                   S1, S2, S3, S4, S5, S6, track)
from widgets import (Badge, Button, Card, ConfidenceBar, Hairline, MicroLabel,
                     Slider)
from _bridge import Bridge

APP_NAME = "Fracture Review"
CLASSES = ["elbow positive", "fingers positive", "forearm positive",
           "humerus positive", "shoulder positive", "wrist positive"]


def find_project():
    """Locate the project root from wherever this file was launched."""
    here = Path(__file__).resolve().parent
    for base in (here, here.parent, here.parent / "Unstructured data", Path.cwd()):
        if (base / "prepared" / "deployment" / "bone_fracture_model.pt").exists():
            return base
        if (base / "prepared" / "runs" / "bench_YOLO11n" / "weights" / "best.pt").exists():
            return base
    return None


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title(APP_NAME)
        self.geometry("1320x840")
        self.minsize(1120, 720)
        self.configure(bg=INK_850)
        self.t = Type(self)

        self.root_dir = find_project()
        self.model = None
        self.manifest = {}
        self.threshold = 0.18
        self.current = None          # Path | None
        self.current_image = None    # PIL.Image
        self.detections = []
        self.truth = []
        self._photo = None
        self._busy = False

        self._load_manifest()
        self.bridge = Bridge(self)
        self._build()
        self.after(60, self._warm_model)

    # ---------------------------------------------------------------- data
    def _load_manifest(self):
        if not self.root_dir:
            return
        mf = self.root_dir / "prepared" / "deployment" / "deployment_manifest.json"
        if mf.exists():
            self.manifest = json.loads(mf.read_text())
            self.threshold = float(self.manifest.get("confidence_threshold", 0.18))

    def _model_path(self):
        a = self.root_dir / "prepared" / "deployment" / "bone_fracture_model.pt"
        b = self.root_dir / "prepared" / "runs" / "bench_YOLO11n" / "weights" / "best.pt"
        return a if a.exists() else b

    def _samples(self):
        d = self.root_dir / "prepared" / "yolo_clean" / "test" / "images"
        return sorted(d.glob("*.jpg")) if d.exists() else []

    def _truth_for(self, stem):
        p = self.root_dir / "prepared" / "yolo_clean" / "test" / "labels" / f"{stem}.txt"
        if not p.exists():
            return []
        out = []
        for line in p.read_text().strip().split("\n"):
            f = line.split()
            if len(f) == 5:
                out.append((int(f[0]), *map(float, f[1:])))
        return out

    # --------------------------------------------------------------- build
    def _build(self):
        self._build_header()
        Hairline(self).pack(fill="x")

        body = tk.Frame(self, bg=INK_850)
        body.pack(fill="both", expand=True)

        self._build_left(body)
        Hairline(body, vertical=True).pack(side="left", fill="y")
        self._build_viewport(body)
        Hairline(body, vertical=True).pack(side="right", fill="y")
        self._build_right(body)

        Hairline(self).pack(fill="x")
        self._build_status()

    def _build_header(self):
        h = tk.Frame(self, bg=INK_850, height=58)
        h.pack(fill="x")
        h.pack_propagate(False)

        left = tk.Frame(h, bg=INK_850)
        left.pack(side="left", padx=(S5, 0))

        mark = tk.Canvas(left, width=22, height=22, bg=INK_850, highlightthickness=0)
        mark.pack(side="left", pady=(18, 0))
        # a clipped bracket - suggests a region of interest without being a logo
        mark.create_line(3, 7, 3, 3, 10, 3, fill=ACCENT, width=2)
        mark.create_line(19, 15, 19, 19, 12, 19, fill=ACCENT, width=2)
        mark.create_oval(9, 9, 13, 13, fill=FINDING, outline="")

        tk.Label(left, text=APP_NAME, font=self.t.display, fg=TXT_HI,
                 bg=INK_850).pack(side="left", padx=(S3, 0), pady=(16, 0))
        tk.Label(left, text="bone radiography", font=self.t.small, fg=TXT_LO,
                 bg=INK_850).pack(side="left", padx=(S3 + 2, 0), pady=(23, 0))

        right = tk.Frame(h, bg=INK_850)
        right.pack(side="right", padx=(0, S5), pady=(17, 0))
        self.badge_model = Badge(right, "YOLO11n", self.t, fg=TXT_MID)
        self.badge_model.pack(side="right")
        self.badge_state = Badge(right, "loading", self.t, fg=WARN, bd_colour="#4A3C20")
        self.badge_state.pack(side="right", padx=(0, S2))

    # ------------------------------------------------------------ left rail
    def _build_left(self, parent):
        col = tk.Frame(parent, bg=INK_800, width=268)
        col.pack(side="left", fill="y")
        col.pack_propagate(False)

        pad = dict(padx=S4)

        MicroLabel(col, "study", self.t).pack(fill="x", pady=(S5, S2), **pad)
        Button(col, "Open radiograph…", self.t, self._open_file,
               kind="primary").pack(fill="x", **pad)

        self.lbl_file = tk.Label(col, text="no study loaded", font=self.t.small,
                                 fg=TXT_LO, bg=INK_800, anchor="w",
                                 wraplength=236, justify="left")
        self.lbl_file.pack(fill="x", pady=(S2, 0), **pad)

        tk.Frame(col, bg=INK_800, height=S5).pack()
        Hairline(col).pack(fill="x", padx=S4)

        MicroLabel(col, "from test set", self.t).pack(fill="x", pady=(S4, S2), **pad)
        self._build_sample_list(col)

        Hairline(col).pack(fill="x", padx=S4, pady=(S3, 0))

        MicroLabel(col, "operating point", self.t).pack(fill="x", pady=(S4, S1), **pad)

        row = tk.Frame(col, bg=INK_800)
        row.pack(fill="x", **pad)
        tk.Label(row, text="confidence", font=self.t.small, fg=TXT_MID,
                 bg=INK_800).pack(side="left")
        self.lbl_thresh = tk.Label(row, text=f"{self.threshold:.2f}",
                                   font=self.t.mono, fg=ACCENT, bg=INK_800)
        self.lbl_thresh.pack(side="right")

        self.slider = Slider(col, self.t, value=self.threshold,
                             on_change=self._on_threshold)
        self.slider.pack(fill="x", padx=S3, pady=(S1, 0))

        self.lbl_hint = tk.Label(col, text="tuned operating point",
                                 font=self.t.small, fg=TXT_LO, bg=INK_800,
                                 anchor="w", wraplength=236, justify="left")
        self.lbl_hint.pack(fill="x", pady=(S1, 0), **pad)

        self.btn_run = Button(col, "Analyse", self.t, self._analyse, kind="primary")
        self.btn_run.pack(fill="x", pady=(S4, S4), **pad)

        # The column is taller than its controls. Rather than leave a void,
        # anchor the foot with the model's identity and measured performance -
        # the operating point above means little without them.
        tk.Frame(col, bg=INK_800).pack(fill="both", expand=True)
        self._build_model_block(col)

    def _build_model_block(self, col):
        Hairline(col).pack(fill="x", padx=S4)
        box = tk.Frame(col, bg=INK_800)
        box.pack(fill="x", padx=S4, pady=(S4, S5))

        MicroLabel(box, "model", self.t).pack(fill="x", pady=(0, S2))

        m = self.manifest.get("metrics_on_test", {})
        rows = [("architecture", self.manifest.get("model", "YOLO11n")),
                ("input", f"{self.manifest.get('image_size', 512)} px"),
                ("mAP@50", f"{m.get('mAP50', '—')}"),
                ("recall", f"{m.get('recall', '—')}")]
        for k, v in rows:
            r = tk.Frame(box, bg=INK_800)
            r.pack(fill="x", pady=1)
            tk.Label(r, text=k, font=self.t.small, fg=TXT_LO,
                     bg=INK_800).pack(side="left")
            tk.Label(r, text=str(v), font=self.t.mono_sm, fg=TXT_MID,
                     bg=INK_800).pack(side="right")

        note = tk.Label(box, text="Screening aid. Misses roughly three "
                                  "fractures in four — not for diagnosis.",
                        font=self.t.small, fg=TXT_LO, bg=INK_800,
                        wraplength=236, justify="left", anchor="w")
        note.pack(fill="x", pady=(S3, 0))

    def _build_sample_list(self, col):
        wrap = tk.Frame(col, bg=INK_750, highlightthickness=1,
                        highlightbackground=LINE)
        wrap.pack(fill="x", padx=S4)

        self.listbox = tk.Listbox(
            wrap, height=7, bg=INK_750, fg=TXT_MID, font=self.t.mono_sm,
            selectbackground=ACCENT, selectforeground="#0A1322",
            highlightthickness=0, bd=0, activestyle="none",
            selectborderwidth=0)
        self.listbox.pack(side="left", fill="both", expand=True, padx=1, pady=1)

        bar = tk.Scrollbar(wrap, command=self.listbox.yview, width=10,
                           bg=INK_750, troughcolor=INK_800, bd=0,
                           highlightthickness=0, activebackground=LINE_HI)
        bar.pack(side="right", fill="y")
        self.listbox.configure(yscrollcommand=bar.set)

        self.samples = self._samples()
        for p in self.samples[:400]:
            self.listbox.insert("end", f"  {p.stem[:30]}")
        self.listbox.bind("<<ListboxSelect>>", self._pick_sample)

    # ------------------------------------------------------------- viewport
    def _build_viewport(self, parent):
        wrap = tk.Frame(parent, bg=INK_900)
        wrap.pack(side="left", fill="both", expand=True)

        self.canvas = tk.Canvas(wrap, bg=INK_900, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda e: self._render())

        strip = tk.Frame(wrap, bg=INK_850, height=34)
        strip.pack(fill="x", side="bottom")
        strip.pack_propagate(False)
        Hairline(strip).pack(fill="x")

        inner = tk.Frame(strip, bg=INK_850)
        inner.pack(fill="both", expand=True, padx=S4)
        self._legend(inner, FINDING, "prediction")
        self._legend(inner, TRUTH, "annotated truth")
        self.lbl_dims = tk.Label(inner, text="", font=self.t.mono_sm,
                                 fg=TXT_LO, bg=INK_850)
        self.lbl_dims.pack(side="right", pady=S2)

    def _legend(self, parent, colour, text):
        box = tk.Frame(parent, bg=INK_850)
        box.pack(side="left", padx=(0, S4), pady=S2)
        c = tk.Canvas(box, width=11, height=11, bg=INK_850, highlightthickness=0)
        c.pack(side="left")
        c.create_rectangle(1, 1, 10, 10, outline=colour, width=2)
        tk.Label(box, text=text, font=self.t.small, fg=TXT_LO,
                 bg=INK_850).pack(side="left", padx=(S1 + 2, 0))

    # ---------------------------------------------------------- right panel
    def _build_right(self, parent):
        col = tk.Frame(parent, bg=INK_800, width=296)
        col.pack(side="right", fill="y")
        col.pack_propagate(False)

        head = tk.Frame(col, bg=INK_800)
        head.pack(fill="x", padx=S4, pady=(S5, S2))
        MicroLabel(head, "findings", self.t).pack(side="left")
        self.lbl_count = tk.Label(head, text="—", font=self.t.mono,
                                  fg=TXT_LO, bg=INK_800)
        self.lbl_count.pack(side="right")

        self.findings = tk.Frame(col, bg=INK_800)
        self.findings.pack(fill="both", expand=True, padx=S4, anchor="n")

        self._empty_findings("Run an analysis to see detections.")

        Hairline(col).pack(fill="x", padx=S4)
        self.summary = tk.Frame(col, bg=INK_800)
        self.summary.pack(fill="x", padx=S4, pady=S4)

    def _empty_findings(self, msg):
        for w in self.findings.winfo_children():
            w.destroy()
        tk.Label(self.findings, text=msg, font=self.t.small, fg=TXT_LO,
                 bg=INK_800, wraplength=250, justify="left",
                 anchor="nw").pack(fill="x", pady=S3)

    # --------------------------------------------------------- status strip
    def _build_status(self):
        s = tk.Frame(self, bg=INK_800, height=30)
        s.pack(fill="x")
        s.pack_propagate(False)
        self.lbl_status = tk.Label(s, text="initialising", font=self.t.mono_sm,
                                   fg=TXT_LO, bg=INK_800)
        self.lbl_status.pack(side="left", padx=S4)
        m = self.manifest.get("metrics_on_test", {})
        txt = (f"mAP@50 {m.get('mAP50', '—')}   recall {m.get('recall', '—')}"
               if m else "metrics unavailable")
        tk.Label(s, text=txt, font=self.t.mono_sm, fg=TXT_LO,
                 bg=INK_800).pack(side="right", padx=S4)

    # ------------------------------------------------------------- actions
    def _warm_model(self):
        if not self.root_dir:
            self.badge_state.destroy()
            self._status("project folder not found - run from inside the project")
            return

        def work():
            import numpy as np
            from ultralytics import YOLO
            m = YOLO(str(self._model_path()))
            # One throwaway pass. The first predict() builds the inference
            # graph and costs ~5s; paying it here keeps the first real click
            # as fast as every click after it.
            m.predict(np.zeros((512, 512, 3), dtype=np.uint8), imgsz=512,
                      device="cpu", verbose=False)
            return m

        self._status("loading model — first run warms the graph…")
        self.bridge.run(work, self._model_ready,
                        lambda e: self._status(f"model failed to load: {e}"))

    def _model_ready(self, model):
        self.model = model
        for w in self.badge_state.winfo_children():
            w.configure(text="ready", fg=TRUTH)
        self.badge_state.configure(highlightbackground="#2A4A35",
                                   highlightcolor="#2A4A35")
        self._status(f"model ready · {self._model_path().name} · CPU inference")

    def _status(self, text):
        self.lbl_status.configure(text=text)

    def _on_threshold(self, v):
        self.threshold = v
        self.lbl_thresh.configure(text=f"{v:.2f}")
        tuned = abs(v - float(self.manifest.get("confidence_threshold", 0.18))) < 0.005
        if tuned:
            self.lbl_hint.configure(text="tuned operating point", fg=TXT_LO)
        elif v < 0.10:
            self.lbl_hint.configure(text="below tuned point — more findings, more false alarms",
                                    fg=WARN)
        elif v > 0.35:
            self.lbl_hint.configure(text="above tuned point — misses most fractures", fg=WARN)
        else:
            self.lbl_hint.configure(text="near tuned point", fg=TXT_LO)

    def _open_file(self):
        p = filedialog.askopenfilename(
            title="Open radiograph",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff"),
                       ("All files", "*.*")])
        if p:
            self._load(Path(p), from_test_set=False)

    def _pick_sample(self, _):
        sel = self.listbox.curselection()
        if sel:
            self._load(self.samples[sel[0]], from_test_set=True)

    def _load(self, path, from_test_set):
        try:
            self.current_image = Image.open(path).convert("RGB")
        except Exception as e:
            self._status(f"could not read image: {type(e).__name__}")
            return
        self.current = path
        self.detections = []
        self.truth = self._truth_for(path.stem) if from_test_set else []
        self.lbl_file.configure(text=path.name, fg=TXT_MID)
        w, h = self.current_image.size
        self.lbl_dims.configure(text=f"{w}×{h}")
        self.lbl_count.configure(text="—")
        self._empty_findings("Press Analyse to run the detector.")
        for w_ in self.summary.winfo_children():
            w_.destroy()
        self._render()
        self._status(f"loaded {path.name}")

    def _analyse(self):
        if self.model is None or self.current_image is None or self._busy:
            if self.current_image is None:
                self._status("open a radiograph first")
            return
        self._busy = True
        self.btn_run.set_enabled(False)
        self._status("running inference…")

        img, conf = self.current_image, self.threshold

        def work():
            import numpy as np
            t0 = time.perf_counter()
            r = self.model.predict(np.array(img), conf=conf, imgsz=512,
                                   device="cpu", verbose=False)[0]
            dets = [{"cls": int(b.cls[0]), "conf": float(b.conf[0]),
                     "xyxy": [float(v) for v in b.xyxy[0].tolist()]}
                    for b in sorted(r.boxes, key=lambda b: -float(b.conf[0]))]
            return dets, (time.perf_counter() - t0) * 1000

        self.bridge.run(work, lambda r: self._done(*r),
                        lambda e: self._fail(e))

    def _fail(self, e):
        self._busy = False
        self.btn_run.set_enabled(True)
        self._status(f"inference failed: {type(e).__name__}: {e}")

    def _done(self, dets, ms):
        self.detections = dets
        self._busy = False
        self.btn_run.set_enabled(True)
        self._render()
        self._show_findings(ms)
        self._status(f"{len(dets)} detection(s) · {ms:.0f} ms · threshold {self.threshold:.2f}")

    # -------------------------------------------------------------- drawing
    def _render(self):
        c = self.canvas
        c.delete("all")
        W, H = c.winfo_width(), c.winfo_height()
        if W < 10 or H < 10:
            return

        if self.current_image is None:
            self._render_empty(W, H)
            return

        iw, ih = self.current_image.size
        pad = S6
        scale = min((W - 2 * pad) / iw, (H - 2 * pad) / ih)
        dw, dh = int(iw * scale), int(ih * scale)
        ox, oy = (W - dw) // 2, (H - dh) // 2

        self._photo = ImageTk.PhotoImage(
            self.current_image.resize((dw, dh), Image.LANCZOS))
        c.create_image(ox, oy, image=self._photo, anchor="nw")
        c.create_rectangle(ox - 1, oy - 1, ox + dw, oy + dh, outline=LINE)

        for cid, cx, cy, bw, bh in self.truth:
            x1 = ox + (cx - bw / 2) * dw
            y1 = oy + (cy - bh / 2) * dh
            x2 = ox + (cx + bw / 2) * dw
            y2 = oy + (cy + bh / 2) * dh
            c.create_rectangle(x1, y1, x2, y2, outline=TRUTH, width=2)
            self._tag(c, x1, y1 - 9, CLASSES[cid], TRUTH, above=True)

        for d in self.detections:
            x1, y1, x2, y2 = [v * scale for v in d["xyxy"]]
            x1, x2 = x1 + ox, x2 + ox
            y1, y2 = y1 + oy, y2 + oy
            c.create_rectangle(x1, y1, x2, y2, outline=FINDING, width=2)
            self._corners(c, x1, y1, x2, y2, FINDING)
            self._tag(c, x1, y2 + 9,
                      f"{CLASSES[d['cls']]}  {d['conf']:.0%}", FINDING)

    def _corners(self, c, x1, y1, x2, y2, colour, n=11):
        """Corner ticks - reads as a measurement overlay rather than a sticker."""
        for X, Y, dx, dy in ((x1, y1, 1, 1), (x2, y1, -1, 1),
                             (x1, y2, 1, -1), (x2, y2, -1, -1)):
            c.create_line(X, Y, X + dx * n, Y, fill=colour, width=3)
            c.create_line(X, Y, X, Y + dy * n, fill=colour, width=3)

    def _tag(self, c, x, y, text, colour, above=False):
        t = c.create_text(x + 5, y, text=text, fill="#0A0D13",
                          font=self.t.small, anchor="w")
        x1, y1, x2, y2 = c.bbox(t)
        r = c.create_rectangle(x1 - 4, y1 - 2, x2 + 4, y2 + 2,
                               fill=colour, outline="")
        c.tag_lower(r, t)

    def _render_empty(self, W, H):
        c = self.canvas
        cx, cy = W // 2, H // 2 - 14
        s = 34
        for X, Y, dx, dy in ((cx - s, cy - s, 1, 1), (cx + s, cy - s, -1, 1),
                             (cx - s, cy + s, 1, -1), (cx + s, cy + s, -1, -1)):
            c.create_line(X, Y, X + dx * 16, Y, fill=LINE_HI, width=2)
            c.create_line(X, Y, X, Y + dy * 16, fill=LINE_HI, width=2)
        c.create_text(cx, cy + s + 30, text="No study loaded",
                      fill=TXT_MID, font=self.t.title)
        c.create_text(cx, cy + s + 52,
                      text="Open a radiograph, or choose one from the test set",
                      fill=TXT_LO, font=self.t.small)

    # ------------------------------------------------------------- findings
    def _show_findings(self, ms):
        for w in self.findings.winfo_children():
            w.destroy()
        for w in self.summary.winfo_children():
            w.destroy()

        n = len(self.detections)
        self.lbl_count.configure(text=f"{n}", fg=FINDING if n else TXT_LO)

        if not n:
            self._empty_findings(
                "No fracture detected above this threshold.\n\n"
                "At 0.25 this model reports nothing on about half of fractured "
                "radiographs. Lower the threshold to trade precision for recall.")
        else:
            for d in self.detections[:8]:
                self._finding_card(d)

        if self.truth:
            self._truth_summary()
        elif self.current and self.detections:
            tk.Label(self.summary, text="uploaded image — no annotation to compare",
                     font=self.t.small, fg=TXT_LO, bg=INK_800,
                     wraplength=250, justify="left").pack(anchor="w")

        tk.Label(self.summary, text=f"inference {ms:.0f} ms · cpu",
                 font=self.t.mono_sm, fg=TXT_LO, bg=INK_800).pack(anchor="w",
                                                                  pady=(S2, 0))

    def _finding_card(self, d):
        card = Card(self.findings)
        card.pack(fill="x", pady=(0, S2))
        inner = tk.Frame(card, bg=INK_750)
        inner.pack(fill="x", padx=S3, pady=S3)

        row = tk.Frame(inner, bg=INK_750)
        row.pack(fill="x")
        tk.Label(row, text=CLASSES[d["cls"]].replace(" positive", ""),
                 font=self.t.body_sb, fg=TXT_HI, bg=INK_750).pack(side="left")
        tk.Label(row, text=f"{d['conf']:.1%}", font=self.t.mono, fg=FINDING,
                 bg=INK_750).pack(side="right")

        ConfidenceBar(inner, d["conf"], FINDING, width=248).pack(fill="x",
                                                                 pady=(S2, 0))

    def _truth_summary(self):
        truth_cls = {c for c, *_ in self.truth}
        pred_cls = {d["cls"] for d in self.detections}
        hit = truth_cls & pred_cls

        tk.Label(self.summary, text=track("annotated truth"), font=self.t.label,
                 fg=TXT_LO, bg=INK_800, anchor="w").pack(fill="x", pady=(0, S2))

        for cid in sorted(truth_cls):
            row = tk.Frame(self.summary, bg=INK_800)
            row.pack(fill="x", pady=1)
            mark = "matched" if cid in hit else "missed"
            colour = TRUTH if cid in hit else WARN
            tk.Label(row, text=CLASSES[cid].replace(" positive", ""),
                     font=self.t.small, fg=TXT_MID, bg=INK_800).pack(side="left")
            tk.Label(row, text=mark, font=self.t.mono_sm, fg=colour,
                     bg=INK_800).pack(side="right")

        if not truth_cls:
            tk.Label(self.summary, text="no fracture annotated — a true negative",
                     font=self.t.small, fg=TXT_LO, bg=INK_800,
                     wraplength=250, justify="left").pack(anchor="w")


if __name__ == "__main__":
    App().mainloop()
