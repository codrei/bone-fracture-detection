"""Small hand-built widgets.

ttk is avoided deliberately. Its themes carry OS chrome - bevels, focus
halos, 3D relief - that cannot be fully removed and immediately dates an
interface. Everything here is flat tk or Canvas drawing, so the look is the
same on Windows, Linux and macOS.
"""
import tkinter as tk
from theme import (INK_750, INK_700, INK_800, LINE, LINE_HI, TXT_HI, TXT_MID,
                   TXT_LO, ACCENT, ACCENT_DIM, S1, S2, S3, track)


class Hairline(tk.Frame):
    """A 1px rule. Borders, never bevels."""

    def __init__(self, master, vertical=False, colour=LINE, **kw):
        if vertical:
            super().__init__(master, width=1, bg=colour, **kw)
        else:
            super().__init__(master, height=1, bg=colour, **kw)
        self.pack_propagate(False)


class MicroLabel(tk.Label):
    """Tracked, uppercase section label. The quiet workhorse of the layout."""

    def __init__(self, master, text, type_, colour=TXT_LO, **kw):
        super().__init__(master, text=track(text), font=type_.label,
                         fg=colour, bg=master["bg"], anchor="w", **kw)


class Button(tk.Frame):
    """Flat button with a real hover and pressed state."""

    def __init__(self, master, text, type_, command=None, kind="ghost",
                 width=None, **kw):
        bg = master["bg"]
        super().__init__(master, bg=bg, highlightthickness=0, **kw)
        self.command, self.kind, self._on = command, kind, True

        if kind == "primary":
            self.rest, self.hover, self.press = ACCENT, "#63ACFF", ACCENT_DIM
            fg = "#0A1322"
        else:
            self.rest, self.hover, self.press = INK_750, INK_700, INK_800
            fg = TXT_HI

        self.inner = tk.Frame(self, bg=self.rest, highlightthickness=1,
                              highlightbackground=LINE if kind != "primary" else ACCENT,
                              highlightcolor=LINE if kind != "primary" else ACCENT)
        self.inner.pack(fill="both", expand=True)
        self.lbl = tk.Label(self.inner, text=text, font=type_.body_sb, fg=fg,
                            bg=self.rest, padx=S3, pady=7)
        if width:
            self.lbl.configure(width=width)
        self.lbl.pack(fill="both", expand=True)

        for w in (self.inner, self.lbl):
            w.bind("<Enter>", self._enter)
            w.bind("<Leave>", self._leave)
            w.bind("<Button-1>", self._down)
            w.bind("<ButtonRelease-1>", self._up)

    def _paint(self, c):
        self.inner.configure(bg=c)
        self.lbl.configure(bg=c)

    def _enter(self, _):
        if self._on:
            self._paint(self.hover)
            self.configure(cursor="hand2")

    def _leave(self, _):
        if self._on:
            self._paint(self.rest)

    def _down(self, _):
        if self._on:
            self._paint(self.press)

    def _up(self, _):
        if self._on:
            self._paint(self.hover)
            if self.command:
                self.command()

    def set_enabled(self, on):
        self._on = on
        self._paint(self.rest if on else INK_800)
        self.lbl.configure(fg=TXT_HI if on else TXT_LO)
        self.configure(cursor="" if not on else "hand2")


class Slider(tk.Canvas):
    """Continuous slider drawn by hand.

    ttk.Scale cannot be styled past its theme's trough, and this value - the
    confidence threshold - is the single most consequential control in the
    app, so it earns a custom one with a live numeric readout.
    """

    def __init__(self, master, type_, lo=0.01, hi=0.90, value=0.18,
                 width=250, on_change=None, **kw):
        super().__init__(master, height=30, width=width, bg=master["bg"],
                         highlightthickness=0, **kw)
        self.lo, self.hi, self.value = lo, hi, value
        self.on_change, self._trackw, self._drag = on_change, width, False
        self.pad = 9
        self.bind("<Button-1>", self._click)
        self.bind("<B1-Motion>", self._click)
        self.bind("<ButtonRelease-1>", self._release)
        self.bind("<Configure>", lambda e: self._redraw())
        self._redraw()

    def _x(self, v):
        t = (v - self.lo) / (self.hi - self.lo)
        return self.pad + t * (self._trackw - 2 * self.pad)

    def _v(self, x):
        t = (x - self.pad) / max(1, self._trackw - 2 * self.pad)
        return max(self.lo, min(self.hi, self.lo + t * (self.hi - self.lo)))

    def _redraw(self):
        self._trackw = self.winfo_width() or self._trackw
        self.delete("all")
        y = 15
        self.create_line(self.pad, y, self._trackw - self.pad, y, fill=LINE, width=3,
                         capstyle="round")
        x = self._x(self.value)
        self.create_line(self.pad, y, x, y, fill=ACCENT, width=3, capstyle="round")
        r = 7 if self._drag else 6
        self.create_oval(x - r, y - r, x + r, y + r, fill="#0E121A",
                         outline=ACCENT, width=2)

    def _click(self, e):
        self._drag = True
        self.value = self._v(e.x)
        self._redraw()
        if self.on_change:
            self.on_change(self.value)

    def _release(self, _):
        self._drag = False
        self._redraw()

    def set(self, v):
        self.value = max(self.lo, min(self.hi, v))
        self._redraw()


class ConfidenceBar(tk.Canvas):
    """Horizontal magnitude bar. Reading a number is slower than seeing a length."""

    def __init__(self, master, value, colour, width=150, **kw):
        super().__init__(master, height=4, width=width, bg=master["bg"],
                         highlightthickness=0, **kw)
        self.create_rectangle(0, 0, width, 4, fill=LINE, outline="")
        self.create_rectangle(0, 0, max(2, width * value), 4, fill=colour, outline="")


class Card(tk.Frame):
    """Raised surface with a hairline. The only container style in the app."""

    def __init__(self, master, **kw):
        super().__init__(master, bg=INK_750, highlightthickness=1,
                         highlightbackground=LINE, highlightcolor=LINE, **kw)


class Badge(tk.Frame):
    """Small status pill - model name, environment, state."""

    def __init__(self, master, text, type_, fg=TXT_MID, bd_colour=LINE, **kw):
        super().__init__(master, bg=master["bg"], highlightthickness=1,
                         highlightbackground=bd_colour, highlightcolor=bd_colour, **kw)
        tk.Label(self, text=text, font=type_.mono_sm, fg=fg, bg=master["bg"],
                 padx=S2, pady=2).pack()


class RatingSelector(tk.Frame):
    """Segmented 1-5 control.

    A dropdown would need a click, a scan and a second click for a value with
    five options - and eight of them stacked reads as a form to fill in. Laid
    out as segments the whole profile is visible and settable at a glance,
    which is what the task actually is.
    """

    SIZE = 28

    def __init__(self, master, type_, lo=1, hi=5, value=3, on_change=None, **kw):
        super().__init__(master, bg=master["bg"], **kw)
        self.lo, self.hi, self.value, self.on_change = lo, hi, value, on_change
        self._cells = []
        for v in range(lo, hi + 1):
            c = tk.Canvas(self, width=self.SIZE, height=self.SIZE,
                          bg=master["bg"], highlightthickness=0)
            c.pack(side="left", padx=(0, 3))
            c.bind("<Button-1>", lambda e, vv=v: self._set(vv))
            c.bind("<Enter>", lambda e, vv=v: self._hover(vv, True))
            c.bind("<Leave>", lambda e, vv=v: self._hover(vv, False))
            self._cells.append(c)
        self._paint()

    def _paint(self, hover=None):
        for i, c in enumerate(self._cells):
            v = self.lo + i
            on = v == self.value
            c.delete("all")
            if on:
                fill, line, fg = ACCENT, ACCENT, "#0A1322"
            elif hover == v:
                fill, line, fg = INK_700, LINE_HI, TXT_HI
            else:
                fill, line, fg = INK_750, LINE, TXT_MID
            c.create_rectangle(1, 1, self.SIZE - 1, self.SIZE - 1,
                               fill=fill, outline=line)
            c.create_text(self.SIZE / 2, self.SIZE / 2 + 1, text=str(v),
                          fill=fg, font=("TkDefaultFont", 9, "bold"))
            c.configure(cursor="hand2")

    def _hover(self, v, on):
        self._paint(v if on else None)

    def _set(self, v):
        self.value = v
        self._paint()
        if self.on_change:
            self.on_change(v)

    def get(self):
        return self.value

    def set(self, v):
        self.value = max(self.lo, min(self.hi, int(v)))
        self._paint()


class ProbabilityBar(tk.Canvas):
    """Probability with the decision threshold marked in place.

    A bare percentage hides the thing that actually decides the label. Showing
    where the cut sits makes a 0.53 visibly different from a 0.94.
    """

    def __init__(self, master, type_, width=330, **kw):
        super().__init__(master, height=46, width=width, bg=master["bg"],
                         highlightthickness=0, **kw)
        self.type_, self._barw = type_, width
        self.bind("<Configure>", lambda e: self._redraw())
        self.p, self.threshold, self.colour = 0.0, 0.5, ACCENT
        self._redraw()

    def show(self, p, threshold, colour):
        self.p, self.threshold, self.colour = p, threshold, colour
        self._redraw()

    def _redraw(self):
        self._barw = self.winfo_width() or self._barw
        self.delete("all")
        w, y, h = self._barw, 20, 10
        self.create_rectangle(0, y, w, y + h, fill=INK_750, outline="")
        self.create_rectangle(0, y, max(2, w * self.p), y + h,
                              fill=self.colour, outline="")
        tx = w * self.threshold
        self.create_line(tx, y - 6, tx, y + h + 6, fill=TXT_HI, width=1)
        self.create_text(tx, y - 11, text=f"threshold {self.threshold:.3f}",
                         fill=TXT_LO, font=self.type_.small,
                         anchor="n" if tx < w * 0.6 else "n")
        self.create_text(0, y + h + 9, text="0", fill=TXT_LO,
                         font=self.type_.mono_sm, anchor="nw")
        self.create_text(w, y + h + 9, text="1", fill=TXT_LO,
                         font=self.type_.mono_sm, anchor="ne")
