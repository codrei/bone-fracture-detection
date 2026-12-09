"""Build YOLO-format datasets from the Phase 1 prepared manifest.

Produces two trees under prepared/:
  yolo_clean/  - the leak-free split (grouped by source name)
  yolo_leaky/  - the original Roboflow split, for the leakage comparison only

Both get the same conversions: polygons -> bounding boxes, 7 classes -> 6.
Images are symlinked rather than copied.
"""
from pathlib import Path
from collections import Counter
import pandas as pd, numpy as np, shutil

BASE = Path(__file__).resolve().parents[1]
PREP = BASE / "prepared"

# Class merge decided in EDA section A1: class 3 (humerus fracture, only 3 objects)
# is folded into class 4 (humerus), then indices are compacted to 0-5.
MERGE = {3: 4}
NEW_NAMES = {0: "elbow positive", 1: "fingers positive", 2: "forearm positive",
             4: "humerus positive", 5: "shoulder positive", 6: "wrist positive"}
NEW_INDEX = {old: new for new, old in enumerate(sorted(NEW_NAMES))}
TARGET_NAMES = [NEW_NAMES[o] for o in sorted(NEW_NAMES)]
final_class = lambda c: NEW_INDEX[MERGE.get(c, c)]


def poly_to_box(pts):
    """Smallest enclosing box of a normalised polygon -> YOLO (cx, cy, w, h)."""
    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)
    return (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0


def convert(src_label: Path):
    if not src_label.exists():
        return []
    out = []
    for line in src_label.read_text().strip().split("\n"):
        p = line.split()
        if len(p) < 5:
            continue
        cid = final_class(int(p[0]))
        v = np.array([float(x) for x in p[1:]], dtype=float)
        if len(v) == 4:
            cx, cy, w, h = v                                  # already a box
        else:
            n = (len(v) // 2) * 2
            cx, cy, w, h = poly_to_box(v[:n].reshape(-1, 2))  # polygon
        cx, cy = min(max(cx, 0.0), 1.0), min(max(cy, 0.0), 1.0)
        w, h = min(max(w, 0.0), 1.0), min(max(h, 0.0), 1.0)
        if w <= 0 or h <= 0:
            continue
        out.append(f"{cid} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    return out


def write_split(root: Path, rows, name):
    (root / name / "images").mkdir(parents=True, exist_ok=True)
    (root / name / "labels").mkdir(parents=True, exist_ok=True)
    cls, nobj, nimg, empty = Counter(), 0, 0, 0
    for img_rel, lab_rel, stem in rows:
        img = BASE / img_rel
        if not img.exists():
            continue
        link = root / name / "images" / f"{stem}.jpg"
        if not link.exists():
            link.symlink_to(img.resolve())
        lines = convert(BASE / lab_rel)
        (root / name / "labels" / f"{stem}.txt").write_text("\n".join(lines))
        for l in lines:
            cls[int(l.split()[0])] += 1
        nobj += len(lines); nimg += 1; empty += (len(lines) == 0)
    return nimg, nobj, empty, cls


def write_yaml(root: Path):
    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(TARGET_NAMES))
    # NOTE: this absolute path is only valid on the machine that wrote it.
    # Anything that relocates the dataset (a Colab upload, another user) must
    # rewrite this line, which the notebooks' setup cell does automatically.
    (root / "data.yaml").write_text(
        f"path: {root.resolve()}\ntrain: train/images\nval: valid/images\n"
        f"test: test/images\nnc: {len(TARGET_NAMES)}\nnames:\n{names}\n")


if __name__ == "__main__":
    man = pd.read_csv(PREP / "split_manifest.csv")
    clean = PREP / "yolo_clean"
    if clean.exists():
        shutil.rmtree(clean)
    print("=== CLEAN (grouped, leak-free) split ===")
    for sp in ["train", "valid", "test"]:
        sub = man[man.split == sp]
        n, o, e, c = write_split(clean, list(zip(sub.path, sub.label_path, sub.stem)), sp)
        print(f"  {sp:6s} {n:5d} images | {o:5d} objects | {e:5d} empty ({e/n:.1%})")
    write_yaml(clean)

    D = BASE / "Bone Fracture/bone fracture detection.v4-v4.yolov8"
    leaky = PREP / "yolo_leaky"
    if leaky.exists():
        shutil.rmtree(leaky)
    excl = set(pd.read_csv(PREP / "excluded_images.csv").stem)
    print("=== LEAKY (original Roboflow) split ===")
    for sp in ["train", "valid", "test"]:
        rows = [(str((D / sp / "images" / f.name).relative_to(BASE)),
                 str((D / sp / "labels" / f"{f.stem}.txt").relative_to(BASE)), f.stem)
                for f in sorted((D / sp / "images").glob("*.jpg")) if f.stem not in excl]
        n, o, e, c = write_split(leaky, rows, sp)
        print(f"  {sp:6s} {n:5d} images | {o:5d} objects | {e:5d} empty ({e/n:.1%})")
    write_yaml(leaky)
    print("\nclasses:", TARGET_NAMES)
