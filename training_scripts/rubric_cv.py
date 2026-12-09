"""C2 - Cross validation for detection.

K-fold CV over the pooled train+valid images, folded BY SOURCE NAME so the
leak-free property of the Phase 1 split is preserved inside every fold.
The held-out test set is never touched.
"""
import os, json, time, shutil, warnings, argparse
warnings.filterwarnings("ignore"); os.environ["YOLO_VERBOSE"] = "False"
from pathlib import Path
import pandas as pd, numpy as np, torch
from ultralytics import YOLO

BASE = Path(__file__).resolve().parents[1] / "prepared"
RUNS = BASE / "runs"; CV = BASE / "cv"
IMGSZ, SEED, BATCH, WORKERS, EPOCHS = 512, 42, 16, 3, 40
NAMES = ["elbow positive", "fingers positive", "forearm positive",
         "humerus positive", "shoulder positive", "wrist positive"]


def build_folds(k=3):
    """Pool train+valid, split sources into k folds, materialise k datasets."""
    man = pd.read_csv(BASE / "split_manifest.csv")
    pool = man[man.split.isin(["train", "valid"])].copy()
    sources = np.array(sorted(pool.source.unique()))
    rng = np.random.default_rng(SEED); rng.shuffle(sources)
    fold_of = {s: i % k for i, s in enumerate(sources)}
    pool["fold"] = pool.source.map(fold_of)
    print(f"pooled {len(pool)} images / {len(sources)} sources into {k} folds")
    print(pool.groupby("fold").size().to_string())

    if CV.exists(): shutil.rmtree(CV)
    src_clean = BASE / "yolo_clean"
    for f in range(k):
        root = CV / f"fold{f}"
        for part, rows in [("train", pool[pool.fold != f]), ("valid", pool[pool.fold == f])]:
            (root / part / "images").mkdir(parents=True, exist_ok=True)
            (root / part / "labels").mkdir(parents=True, exist_ok=True)
            for stem in rows.stem:
                for split_try in ["train", "valid", "test"]:
                    img = src_clean / split_try / "images" / f"{stem}.jpg"
                    lab = src_clean / split_try / "labels" / f"{stem}.txt"
                    if img.exists():
                        link = root / part / "images" / f"{stem}.jpg"
                        if not link.exists(): link.symlink_to(img.resolve())
                        shutil.copy(lab, root / part / "labels" / f"{stem}.txt")
                        break
        names = "\n".join(f"  {i}: {n}" for i, n in enumerate(NAMES))
        (root / "data.yaml").write_text(
            f"path: {root.resolve()}\ntrain: train/images\nval: valid/images\n"
            f"nc: {len(NAMES)}\nnames:\n{names}\n")
    return k


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--k", type=int, default=3)
    a = ap.parse_args()
    k = build_folds(a.k)
    rows = []
    out = RUNS / "cv_results.csv"
    if out.exists(): rows = pd.read_csv(out).to_dict("records")
    done = {r["fold"] for r in rows}
    for f in range(k):
        if f in done:
            print(f"-- fold {f} already done, skipping", flush=True); continue
        print(f"==> CV fold {f+1}/{k}", flush=True)
        t0 = time.time(); m = YOLO("yolo11n.pt")
        m.train(data=str(CV / f"fold{f}" / "data.yaml"), epochs=EPOCHS, imgsz=IMGSZ,
                batch=BATCH, seed=SEED, deterministic=True, project=str(RUNS),
                name=f"cv_fold{f}", exist_ok=True, verbose=False, plots=False,
                device=0, workers=WORKERS, patience=0)
        r = m.val(data=str(CV / f"fold{f}" / "data.yaml"), split="val", imgsz=IMGSZ,
                  batch=BATCH, project=str(RUNS), name=f"cv_fold{f}_val",
                  exist_ok=True, verbose=False, device=0)
        rows.append({"fold": f, "mAP50": round(float(r.box.map50), 4),
                     "mAP50_95": round(float(r.box.map), 4),
                     "precision": round(float(r.box.mp), 4),
                     "recall": round(float(r.box.mr), 4),
                     "train_min": round((time.time() - t0) / 60, 1)})
        print(f"    fold {f}: mAP50={rows[-1]['mAP50']:.4f}", flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)
        torch.cuda.empty_cache()
    df = pd.DataFrame(rows)
    print("\n=== CV RESULTS ===", flush=True)
    print(df.to_string(index=False), flush=True)
    print(f"\nmAP50    mean {df.mAP50.mean():.4f}  std {df.mAP50.std():.4f}", flush=True)
    print(f"mAP50-95 mean {df.mAP50_95.mean():.4f}  std {df.mAP50_95.std():.4f}", flush=True)
