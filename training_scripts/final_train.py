"""Phase 3-5: train winner long, evaluate once on test, quantify leakage."""
import os, time, json, warnings, argparse
warnings.filterwarnings("ignore"); os.environ["YOLO_VERBOSE"]="False"
from pathlib import Path
import torch
from ultralytics import YOLO

BASE = Path(__file__).resolve().parents[1] / "prepared"
RUNS = BASE/"runs"
IMGSZ, SEED, BATCH, WORKERS = 512, 42, 16, 3

def train(weights, data_yaml, tag, epochs):
    m = YOLO(weights); t0=time.time()
    m.train(data=str(data_yaml), epochs=epochs, imgsz=IMGSZ, batch=BATCH, seed=SEED,
            deterministic=True, project=str(RUNS), name=tag, exist_ok=True,
            verbose=False, plots=True, device=0, workers=WORKERS, patience=30)
    return m, (time.time()-t0)/60

def evaluate(m, data_yaml, split, tag):
    r = m.val(data=str(data_yaml), split=split, imgsz=IMGSZ, batch=BATCH,
              project=str(RUNS), name=tag, exist_ok=True, verbose=False, device=0)
    b=r.box; names = m.names if isinstance(m.names, dict) else dict(enumerate(m.names))
    per={}
    for i, ci in enumerate(b.ap_class_index):
        per[names[int(ci)]] = {"AP50":round(float(b.ap50[i]),4),
                               "precision":round(float(b.p[i]),4),
                               "recall":round(float(b.r[i]),4)}
    return {"mAP50":round(float(b.map50),4),"mAP50_95":round(float(b.map),4),
            "precision":round(float(b.mp),4),"recall":round(float(b.mr),4),"per_class":per}

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--weights",default="yolo11n.pt"); ap.add_argument("--name",default="YOLO11n")
    ap.add_argument("--epochs",type=int,default=150)
    a=ap.parse_args(); out={"model":a.name,"epochs":a.epochs,"batch":BATCH,"imgsz":IMGSZ}

    print(f"=== PHASE 3: {a.name} on CLEAN split, {a.epochs} epochs ===",flush=True)
    m,mins = train(a.weights, BASE/"yolo_clean/data.yaml", f"final_{a.name}", a.epochs)
    out["clean_train_min"]=round(mins,1)
    out["clean_val"]  = evaluate(m, BASE/"yolo_clean/data.yaml","val", f"final_{a.name}_val")
    out["clean_test"] = evaluate(m, BASE/"yolo_clean/data.yaml","test",f"final_{a.name}_test")
    print(f"  val mAP50={out['clean_val']['mAP50']:.4f} | TEST mAP50={out['clean_test']['mAP50']:.4f}",flush=True)
    (RUNS/f"final_results_{a.name}.json").write_text(json.dumps(out,indent=2))

    torch.cuda.empty_cache()
    print(f"=== PHASE 5: same model+settings on LEAKY (original) split ===",flush=True)
    m2,mins2 = train(a.weights, BASE/"yolo_leaky/data.yaml", f"leaky_{a.name}", a.epochs)
    out["leaky_train_min"]=round(mins2,1)
    out["leaky_test"]=evaluate(m2, BASE/"yolo_leaky/data.yaml","test",f"leaky_{a.name}_test")
    out["inflation_mAP50"]=round(out["leaky_test"]["mAP50"]-out["clean_test"]["mAP50"],4)
    out["inflation_factor"]=round(out["leaky_test"]["mAP50"]/max(out["clean_test"]["mAP50"],1e-9),2)
    print(f"  LEAKY test mAP50={out['leaky_test']['mAP50']:.4f}",flush=True)
    print(f"  INFLATION: {out['inflation_mAP50']:+.4f} ({out['inflation_factor']}x)",flush=True)
    (RUNS/f"final_results_{a.name}.json").write_text(json.dumps(out,indent=2))
    print("\n=== DONE ===",flush=True); print(json.dumps(out,indent=2),flush=True)
