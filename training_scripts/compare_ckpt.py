"""Select on validation, report on test - compare 40-epoch vs 150-epoch checkpoints."""
import os, json, warnings; warnings.filterwarnings("ignore"); os.environ["YOLO_VERBOSE"]="False"
from pathlib import Path
from ultralytics import YOLO
BASE=Path(__file__).resolve().parents[1] / "prepared"; RUNS=BASE/"runs"
DATA=BASE/"yolo_clean/data.yaml"
CKPTS={"40-epoch (benchmark)":RUNS/"bench_YOLO11n/weights/best.pt",
       "150-epoch (early-stopped @53)":RUNS/"final_YOLO11n/weights/best.pt"}
def ev(m,split,tag):
    r=m.val(data=str(DATA),split=split,imgsz=512,batch=16,project=str(RUNS),
            name=tag,exist_ok=True,verbose=False,device=0)
    return {"mAP50":round(float(r.box.map50),4),"mAP50_95":round(float(r.box.map),4),
            "precision":round(float(r.box.mp),4),"recall":round(float(r.box.mr),4)}
out={}
for name,p in CKPTS.items():
    if not p.exists(): print(f"MISSING {p}"); continue
    m=YOLO(str(p)); t=name.split()[0]
    out[name]={"val":ev(m,"val",f"cmp_{t}_val"),"test":ev(m,"test",f"cmp_{t}_test")}
    print(f"{name}\n  val  {out[name]['val']}\n  test {out[name]['test']}", flush=True)
(RUNS/"checkpoint_comparison.json").write_text(json.dumps(out,indent=2))
best=max(out,key=lambda k:out[k]["val"]["mAP50"])
print(f"\nSELECTED ON VALIDATION: {best}")
print(f"  its TEST mAP50 = {out[best]['test']['mAP50']:.4f}")
