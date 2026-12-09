"""C5 - test whether treating class imbalance helps this detector.

Ultralytics exposes no per-class loss weighting, so the standard lever is
oversampling: duplicate training images containing rare classes until the
class counts even out. Validation is left untouched.
"""
import os, json, time, shutil, warnings
warnings.filterwarnings("ignore"); os.environ["YOLO_VERBOSE"] = "False"
from pathlib import Path
from collections import Counter
import pandas as pd, torch
from ultralytics import YOLO

BASE = Path(__file__).resolve().parents[1] / "prepared"
SRC, OUT, RUNS = BASE / "yolo_clean", BASE / "yolo_oversampled", BASE / "runs"
IMGSZ, SEED, BATCH, WORKERS, EPOCHS = 512, 42, 16, 3, 40
NAMES = ["elbow positive", "fingers positive", "forearm positive",
         "humerus positive", "shoulder positive", "wrist positive"]


def build():
    counts = Counter()
    per_image = {}
    for lab in sorted((SRC / "train" / "labels").glob("*.txt")):
        cls = [int(l.split()[0]) for l in lab.read_text().strip().split("\n") if l.strip()]
        per_image[lab.stem] = cls
        counts.update(cls)
    target = max(counts.values())
    weight = {c: target / n for c, n in counts.items()}
    print("class counts before:", {NAMES[c]: n for c, n in sorted(counts.items())})
    print("duplication weights:", {NAMES[c]: round(w, 2) for c, w in sorted(weight.items())})

    if OUT.exists():
        shutil.rmtree(OUT)
    for split in ["train", "valid"]:
        (OUT / split / "images").mkdir(parents=True, exist_ok=True)
        (OUT / split / "labels").mkdir(parents=True, exist_ok=True)

    # validation is copied unchanged - the comparison must be on identical data
    for f in (SRC / "valid" / "images").glob("*.jpg"):
        (OUT / "valid" / "images" / f.name).symlink_to(f.resolve())
    for f in (SRC / "valid" / "labels").glob("*.txt"):
        shutil.copy(f, OUT / "valid" / "labels" / f.name)

    after = Counter(); n_img = 0
    for stem, cls in per_image.items():
        # negatives keep a factor of 1: changing their share would change what
        # the model learns about healthy bone, which is a different experiment
        reps = 1 if not cls else max(1, round(max(weight[c] for c in cls)))
        src_img = SRC / "train" / "images" / f"{stem}.jpg"
        src_lab = SRC / "train" / "labels" / f"{stem}.txt"
        if not src_img.exists():
            continue
        for r in range(reps):
            tag = stem if r == 0 else f"{stem}__dup{r}"
            (OUT / "train" / "images" / f"{tag}.jpg").symlink_to(src_img.resolve())
            shutil.copy(src_lab, OUT / "train" / "labels" / f"{tag}.txt")
            after.update(cls); n_img += 1

    print("class counts after :", {NAMES[c]: n for c, n in sorted(after.items())})
    print(f"train images: {len(per_image)} -> {n_img}")
    print(f"imbalance ratio: {max(counts.values())/min(counts.values()):.1f}:1 -> "
          f"{max(after.values())/min(after.values()):.1f}:1")

    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(NAMES))
    (OUT / "data.yaml").write_text(
        f"path: {OUT.resolve()}\ntrain: train/images\nval: valid/images\n"
        f"nc: {len(NAMES)}\nnames:\n{names}\n")
    return counts, after


if __name__ == "__main__":
    before, after = build()
    t0 = time.time()
    print("\n==> training YOLO11n on the oversampled set (40 epochs)", flush=True)
    m = YOLO("yolo11n.pt")
    m.train(data=str(OUT / "data.yaml"), epochs=EPOCHS, imgsz=IMGSZ, batch=BATCH,
            seed=SEED, deterministic=True, project=str(RUNS), name="imbalance_oversampled",
            exist_ok=True, verbose=False, plots=False, device=0, workers=WORKERS, patience=0)
    r = m.val(data=str(OUT / "data.yaml"), split="val", imgsz=IMGSZ, batch=BATCH,
              project=str(RUNS), name="imbalance_oversampled_val", exist_ok=True,
              verbose=False, device=0)
    b = r.box
    names = m.names if isinstance(m.names, dict) else dict(enumerate(m.names))
    out = {"treatment": "oversampled rare classes", "epochs": EPOCHS,
           "train_min": round((time.time() - t0) / 60, 1),
           "ratio_before": round(max(before.values()) / min(before.values()), 2),
           "ratio_after": round(max(after.values()) / min(after.values()), 2),
           "mAP50": round(float(b.map50), 4), "mAP50_95": round(float(b.map), 4),
           "precision": round(float(b.mp), 4), "recall": round(float(b.mr), 4),
           "per_class": {names[int(c)]: {"AP50": round(float(b.ap50[i]), 4),
                                         "recall": round(float(b.r[i]), 4)}
                         for i, c in enumerate(b.ap_class_index)}}
    (RUNS / "imbalance_oversampled.json").write_text(json.dumps(out, indent=2))
    print(f"\nOVERSAMPLED  mAP50={out['mAP50']:.4f}  recall={out['recall']:.4f}", flush=True)
    base = pd.read_csv(RUNS / "benchmark_results.csv")
    b0 = base[base.model == "YOLO11n"].iloc[0]
    print(f"BASELINE     mAP50={b0.mAP50:.4f}  recall={b0.recall:.4f}", flush=True)
    print(f"DIFFERENCE   {out['mAP50']-b0.mAP50:+.4f}  (CV noise floor is +/-0.0209)", flush=True)
