"""Train YOLO11n on the LEAKY split at benchmark settings (40 epochs, patience 0)
so the leakage comparison applies to the SAME model configuration we selected."""
import os, json, time, warnings; warnings.filterwarnings("ignore"); os.environ["YOLO_VERBOSE"]="False"
from pathlib import Path
from ultralytics import YOLO
BASE=Path(__file__).resolve().parents[1] / "prepared"; RUNS=BASE/"runs"
t0=time.time()
m=YOLO("yolo11n.pt")
m.train(data=str(BASE/"yolo_leaky/data.yaml"), epochs=40, imgsz=512, batch=16, seed=42,
        deterministic=True, project=str(RUNS), name="leaky40_YOLO11n", exist_ok=True,
        verbose=False, plots=True, device=0, workers=3, patience=0)
mins=(time.time()-t0)/60
def ev(mm,data,split,tag):
    r=mm.val(data=str(data),split=split,imgsz=512,batch=16,project=str(RUNS),
             name=tag,exist_ok=True,verbose=False,device=0)
    b=r.box; names=mm.names if isinstance(mm.names,dict) else dict(enumerate(mm.names))
    per={names[int(c)]:{"AP50":round(float(b.ap50[i]),4),"recall":round(float(b.r[i]),4)}
         for i,c in enumerate(b.ap_class_index)}
    return {"mAP50":round(float(b.map50),4),"mAP50_95":round(float(b.map),4),
            "precision":round(float(b.mp),4),"recall":round(float(b.mr),4),"per_class":per}
res={"model":"YOLO11n","epochs":40,"patience":0,"train_min":round(mins,1),
     "leaky_test":ev(m,BASE/"yolo_leaky/data.yaml","test","leaky40_test")}
clean=json.load(open(RUNS/"checkpoint_comparison.json"))["40-epoch (benchmark)"]["test"]
res["clean_test"]=clean
res["inflation_mAP50"]=round(res["leaky_test"]["mAP50"]-clean["mAP50"],4)
res["inflation_factor"]=round(res["leaky_test"]["mAP50"]/max(clean["mAP50"],1e-9),2)
(RUNS/"leakage_matched_40ep.json").write_text(json.dumps(res,indent=2))
print(f"\nCLEAN test mAP50 = {clean['mAP50']:.4f}", flush=True)
print(f"LEAKY test mAP50 = {res['leaky_test']['mAP50']:.4f}", flush=True)
print(f"INFLATION: {res['inflation_mAP50']:+.4f} ({res['inflation_factor']}x)", flush=True)
