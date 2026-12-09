"""C3 - Hyperparameter tuning, and B2 - a trained-from-scratch baseline.

Grid is deliberately small and focused on the two settings that matter most for
a small fine-tuning job: learning rate and optimiser. Every config is otherwise
identical to the benchmark run, so differences are attributable to the grid.
Selection is on the validation set; the test set is not touched.
"""
import os, json, time, warnings
warnings.filterwarnings("ignore"); os.environ["YOLO_VERBOSE"] = "False"
from pathlib import Path
import pandas as pd, torch
from ultralytics import YOLO

BASE = Path(__file__).resolve().parents[1] / "prepared"
DATA = BASE / "yolo_clean" / "data.yaml"; RUNS = BASE / "runs"
IMGSZ, SEED, BATCH, WORKERS, EPOCHS = 512, 42, 16, 3, 40

GRID = [
    {"tag": "lr0.01_SGD",     "lr0": 0.01,   "optimizer": "SGD"},
    {"tag": "lr0.005_SGD",    "lr0": 0.005,  "optimizer": "SGD"},
    {"tag": "lr0.001_AdamW",  "lr0": 0.001,  "optimizer": "AdamW"},
    {"tag": "lr0.0005_AdamW", "lr0": 0.0005, "optimizer": "AdamW"},
]


def run(cfg, pretrained=True):
    t0 = time.time()
    m = YOLO("yolo11n.pt" if pretrained else "yolo11n.yaml")
    m.train(data=str(DATA), epochs=EPOCHS, imgsz=IMGSZ, batch=BATCH, seed=SEED,
            deterministic=True, project=str(RUNS), name=f"tune_{cfg['tag']}",
            exist_ok=True, verbose=False, plots=False, device=0, workers=WORKERS,
            patience=0, lr0=cfg["lr0"], optimizer=cfg["optimizer"])
    r = m.val(data=str(DATA), split="val", imgsz=IMGSZ, batch=BATCH,
              project=str(RUNS), name=f"tune_{cfg['tag']}_val", exist_ok=True,
              verbose=False, device=0)
    return {"config": cfg["tag"], "lr0": cfg["lr0"], "optimizer": cfg["optimizer"],
            "pretrained": pretrained,
            "mAP50": round(float(r.box.map50), 4), "mAP50_95": round(float(r.box.map), 4),
            "precision": round(float(r.box.mp), 4), "recall": round(float(r.box.mr), 4),
            "train_min": round((time.time() - t0) / 60, 1)}


if __name__ == "__main__":
    out = RUNS / "tuning_results.csv"
    rows = pd.read_csv(out).to_dict("records") if out.exists() else []
    done = {r["config"] for r in rows}

    for cfg in GRID:
        if cfg["tag"] in done:
            print(f"-- {cfg['tag']} done, skipping", flush=True); continue
        print(f"==> tuning {cfg['tag']}", flush=True)
        rows.append(run(cfg)); print(f"    mAP50={rows[-1]['mAP50']:.4f}", flush=True)
        pd.DataFrame(rows).to_csv(out, index=False); torch.cuda.empty_cache()

    # B2 baseline: same architecture, same settings, but NO COCO pretraining.
    if "scratch_no_pretrain" not in done:
        print("==> baseline: YOLO11n from scratch (no pretrained weights)", flush=True)
        r = run({"tag": "scratch_no_pretrain", "lr0": 0.01, "optimizer": "SGD"},
                pretrained=False)
        r["config"] = "scratch_no_pretrain"; rows.append(r)
        print(f"    mAP50={r['mAP50']:.4f}", flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)

    df = pd.DataFrame(rows).sort_values("mAP50", ascending=False)
    print("\n=== TUNING RESULTS (validation) ===", flush=True)
    print(df.to_string(index=False), flush=True)
