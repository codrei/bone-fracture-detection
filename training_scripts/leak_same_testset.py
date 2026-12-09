"""Correct leakage measurement: evaluate BOTH models on the SAME (clean) test set.
The leaky-trained model saw source images for 91.1% of it; the clean model saw none.
Same test set, same metric -> the difference is leakage, not test-set difficulty."""
import os, json, warnings; warnings.filterwarnings("ignore"); os.environ["YOLO_VERBOSE"]="False"
from pathlib import Path
from ultralytics import YOLO
BASE=Path(__file__).resolve().parents[1] / "prepared"; RUNS=BASE/"runs"
CLEAN_DATA=BASE/"yolo_clean/data.yaml"
M={"clean-trained (honest)": RUNS/"bench_YOLO11n/weights/best.pt",
   "leaky-trained (saw 91% of these sources)": RUNS/"leaky40_YOLO11n/weights/best.pt"}
out={}
for name,p in M.items():
    if not p.exists(): print("MISSING",p); continue
    r=YOLO(str(p)).val(data=str(CLEAN_DATA),split="test",imgsz=512,batch=16,
                       project=str(RUNS),name=f"same_test_{name[:5]}",exist_ok=True,
                       verbose=False,device=0)
    b=r.box
    out[name]={"mAP50":round(float(b.map50),4),"mAP50_95":round(float(b.map),4),
               "precision":round(float(b.mp),4),"recall":round(float(b.mr),4)}
    print(f"{name}: {out[name]}",flush=True)
k=list(out); d=out[k[1]]["mAP50"]-out[k[0]]["mAP50"]
out["inflation_mAP50"]=round(d,4)
out["inflation_factor"]=round(out[k[1]]["mAP50"]/max(out[k[0]]["mAP50"],1e-9),2)
out["note"]="Both evaluated on the identical clean test set (620 imgs, 353 objects). Leaky model trained on original Roboflow split, which contains source images for 565/620 (91.1%) of this test set."
(RUNS/"leakage_same_testset.json").write_text(json.dumps(out,indent=2))
print(f"\nINFLATION on identical test set: {d:+.4f} ({out['inflation_factor']}x)",flush=True)
