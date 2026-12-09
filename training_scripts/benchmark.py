"""Phase 2: benchmark detection architectures under identical settings."""
import os, time, warnings, argparse
warnings.filterwarnings("ignore"); os.environ["YOLO_VERBOSE"]="False"
from pathlib import Path
import pandas as pd, torch
from ultralytics import YOLO, RTDETR

BASE = Path(__file__).resolve().parents[1] / "prepared"
DATA = BASE/"yolo_clean"/"data.yaml"
RUNS = BASE/"runs"
EPOCHS = int(os.environ.get("EPOCHS", 40))
IMGSZ, SEED = 512, 42

MODELS = [
    ("YOLOv8n",  "yolov8n.pt",  YOLO,   16),
    ("YOLOv8s",  "yolov8s.pt",  YOLO,   16),
    ("YOLO11n",  "yolo11n.pt",  YOLO,   16),
    ("YOLO11s",  "yolo11s.pt",  YOLO,   16),
    ("RT-DETR-l","rtdetr-l.pt", RTDETR,  8),
]

def run(name, weights, loader, batch):
    t0=time.time(); m=loader(weights)
    m.train(data=str(DATA), epochs=EPOCHS, imgsz=IMGSZ, batch=batch, seed=SEED,
            deterministic=True, project=str(RUNS), name=f"bench_{name}",
            exist_ok=True, verbose=False, plots=False, val=True, patience=0,
            device=0, workers=3)
    mins=(time.time()-t0)/60
    r=m.val(data=str(DATA), split="val", imgsz=IMGSZ, batch=batch,
            project=str(RUNS), name=f"bench_{name}_val", exist_ok=True,
            verbose=False, device=0)
    b=r.box
    return {"model":name,"params_M":round(sum(p.numel() for p in m.model.parameters())/1e6,2),
            "batch":batch,"epochs":EPOCHS,"train_min":round(mins,1),
            "mAP50":round(float(b.map50),4),"mAP50_95":round(float(b.map),4),
            "precision":round(float(b.mp),4),"recall":round(float(b.mr),4)}

if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--only",default=None); a=ap.parse_args()
    todo=[m for m in MODELS if a.only is None or m[0] in a.only.split(",")]
    print(f"GPU: {torch.cuda.get_device_name(0)} | epochs={EPOCHS} | imgsz={IMGSZ}", flush=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    out=RUNS/"benchmark_results.csv"
    rows=pd.read_csv(out).to_dict("records") if out.exists() else []
    done={r["model"] for r in rows}
    for name,w,ld,bs in todo:
        if name in done:
            print(f"-- {name}: already done, skipping", flush=True); continue
        print(f"==> training {name} (batch={bs}) ...", flush=True)
        try:
            r=run(name,w,ld,bs); rows.append(r)
            print(f"    {name}: mAP50={r['mAP50']:.4f}  mAP50-95={r['mAP50_95']:.4f}  ({r['train_min']} min)", flush=True)
        except Exception as e:
            print(f"    {name} FAILED: {type(e).__name__}: {e}", flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)
        torch.cuda.empty_cache()
    print("\n=== BENCHMARK RESULTS (validation set) ===", flush=True)
    print(pd.DataFrame(rows).sort_values("mAP50",ascending=False).to_string(index=False), flush=True)
