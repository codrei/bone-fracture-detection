"""Shared visual language for the CS_ELECT1 desktop tools.

The palette is built around a radiology reading-room convention: a dark,
low-luminance shell so the bright region of interest - the radiograph, or a
data panel - is the brightest thing on screen and the eye goes there first.
Chrome recedes; content leads.
"""
import tkinter.font as tkfont


# --- colour -----------------------------------------------------------------
# Neutral ramp is slightly blue-shifted; pure greys read as "unfinished" next
# to a greyscale radiograph, and the cool cast separates UI from image.
INK_900 = "#090C11"   # viewport well - deeper than the shell
INK_850 = "#0E121A"   # app ground
INK_800 = "#141924"   # panel
INK_750 = "#1A2130"   # raised: inputs, cards
INK_700 = "#212A3B"   # hover
LINE    = "#263142"   # hairline
LINE_HI = "#38475F"   # hairline, emphasised

TXT_HI  = "#E9EEF7"
TXT_MID = "#93A3B8"
TXT_LO  = "#5E6E85"

ACCENT     = "#4D9EFF"   # interactive
ACCENT_DIM = "#2B5F9E"
FINDING    = "#FF7A7A"   # model predictions
TRUTH      = "#5BD98A"   # annotated ground truth
WARN       = "#FFC56D"

# --- spacing ----------------------------------------------------------------
# One scale, used everywhere. Mixed ad-hoc padding is the clearest tell of an
# interface nobody designed.
S1, S2, S3, S4, S5, S6, S7 = 4, 8, 12, 16, 22, 30, 42


def _pick(root, *candidates):
    """First font family that actually exists on this machine."""
    have = {f.lower() for f in tkfont.families(root)}
    for c in candidates:
        if c.lower() in have:
            return c
    return "TkDefaultFont"


class Type:
    """Type ramp. Built once a root window exists, since font discovery needs it."""

    def __init__(self, root):
        ui = _pick(root, "Segoe UI", "Inter", "SF Pro Text", "Ubuntu", "DejaVu Sans")
        mono = _pick(root, "JetBrains Mono", "Cascadia Mono", "Consolas",
                     "SF Mono", "DejaVu Sans Mono")
        self.family, self.mono_family = ui, mono
        self.display = (ui, 17, "bold")
        self.title   = (ui, 12, "bold")
        self.body    = (ui, 10)
        self.body_sb = (ui, 10, "bold")
        self.small   = (ui, 9)
        self.label   = (ui, 8, "bold")      # used with track() for micro-labels
        self.mono    = (mono, 10)
        self.mono_sm = (mono, 9)
        self.mono_lg = (mono, 15, "bold")


def track(text):
    """Letter-spacing by hand - Tk has no tracking, and micro-labels need it."""
    return " ".join(text.upper())
