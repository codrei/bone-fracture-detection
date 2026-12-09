"""C5 (continued) - balance the classes by REMOVING data, and measure the cost.

Unlike oversampling, undersampling can reach an exact 1:1 ratio. The question
is what deleting 36% of the annotated objects does to a model whose binding
constraint is already the amount of labelled data.
"""
import os, json, time, shutil, random, warnings
warnings.filterwarnings("ignore"); os.environ["YOLO_VERBOSE"] = "False"
from pathlib import Path
from collections import Counter
import pandas as pd, torch
from ultralytics import YOLO

BASE = Path(__file__).resolve().parents[1] / "prepared"
SRC, OUT, RUNS = BASE / "yolo_clean", BASE / "yolo_undersampled", BASE / "runs"
IMGSZ, SEED, BATCH, WORKERS, EPOCHS = 512, 42, 16, 3, 40
NAMES = ["elbow positive", "fingers positive", "forearm positive",
         "humerus positive", "shoulder positive", "wrist positive"]


def build():
    imgs = {}
    for lab in sorted((SRC / "train" / "labels").glob("*.txt")):
        imgs[lab.stem] = [int(l.split()[0])
                          for l in lab.read_text().strip().split("\n") if l.strip()]
    counts = Counter(c for v in imgs.values() for c in v)
    target = min(counts.values())
    print("before:", {NAMES[c]: n for c, n in sorted(counts.items())},
          f" ratio {max(counts.values())/target:.1f}:1")

    random.seed(SEED)
    kept, cur, removed = dict(imgs), Counter(counts), 0
    while True:
        over = {c for c, n in cur.items() if n > target}
        if not over:
            break
        best, bs = None, 0
        for k, v in kept.items():
            if not v:
                continue
            s = sum(1 for c in v if c in over) - 2 * sum(1 for c in v if c not in over)
            if s > bs:
                best, bs = k, s
        if best is None:
            break
        for c in kept[best]:
            cur[c] -= 1
        del kept[best]; removed += 1

    print("after :", {NAMES[c]: n for c, n in sorted(cur.items())},
          f" ratio {max(cur.values())/max(min(cur.values()),1):.1f}:1")
    print(f"removed {removed} annotated images | objects "
          f"{sum(counts.values())} -> {sum(cur.values())} "
          f"({sum(cur.values())/sum(counts.values()):.0%} kept)")

    if OUT.exists():
        shutil.rmtree(OUT)
    for split in ["train", "valid"]:
        (OUT / split / "images").mkdir(parents=True, exist_ok=True)
        (OUT / split / "labels").mkdir(parents=True, exist_ok=True)
    # validation untouched - the comparison must be on identical data
    for f in (SRC / "valid" / "images").glob("*.jpg"):
        (OUT / "valid" / "images" / f.name).symlink_to(f.resolve())
    for f in (SRC / "valid" / "labels").glob("*.txt"):
        shutil.copy(f, OUT / "valid" / "labels" / f.name)
    for stem in kept:
        img = SRC / "train" / "images" / f"{stem}.jpg"
        if img.exists():
            (OUT / "train" / "images" / f"{stem}.jpg").symlink_to(img.resolve())
            shutil.copy(SRC / "train" / "labels" / f"{stem}.txt",
                        OUT / "train" / "labels" / f"{stem}.txt")
    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(NAMES))
    (OUT / "data.yaml").write_text(
        f"path: {OUT.resolve()}\ntrain: train/images\nval: valid/images\n"
        f"nc: {len(NAMES)}\nnames:\n{names}\n")
    return counts, cur, removed, len(kept)


if __name__ == "__main__":
    before, after, removed, n_kept = build()
    t0 = time.time()
    print(f"\n==> training YOLO11n on the undersampled set ({n_kept} images)", flush=True)
    m = YOLO("yolo11n.pt")
    m.train(data=str(OUT / "data.yaml"), epochs=EPOCHS, imgsz=IMGSZ, batch=BATCH,
            seed=SEED, deterministic=True, project=str(RUNS), name="imbalance_undersampled",
            exist_ok=True, verbose=False, plots=False, device=0, workers=WORKERS, patience=0)
    r = m.val(data=str(OUT / "data.yaml"), split="val", imgsz=IMGSZ, batch=BATCH,
              project=str(RUNS), name="imbalance_undersampled_val", exist_ok=True,
              verbose=False, device=0)
    b = r.box
    names = m.names if isinstance(m.names, dict) else dict(enumerate(m.names))
    out = {"treatment": "undersampled to 1:1", "epochs": EPOCHS,
           "train_min": round((time.time()-t0)/60, 1),
           "images_removed": removed, "train_images": n_kept,
           "objects_before": sum(before.values()), "objects_after": sum(after.values()),
           "ratio_before": round(max(before.values())/min(before.values()), 2),
           "ratio_after": round(max(after.values())/max(min(after.values()),1), 2),
           "mAP50": round(float(b.map50), 4), "mAP50_95": round(float(b.map), 4),
           "precision": round(float(b.mp), 4), "recall": round(float(b.mr), 4),
           "per_class": {names[int(c)]: {"AP50": round(float(b.ap50[i]), 4),
                                         "recall": round(float(b.r[i]), 4)}
                         for i, c in enumerate(b.ap_class_index)}}
    (RUNS / "imbalance_undersampled.json").write_text(json.dumps(out, indent=2))
    print(f"\nUNDERSAMPLED mAP50={out['mAP50']:.4f} recall={out['recall']:.4f}", flush=True)
