"""
failure_logger.py — Saves failure_report.csv, per-epoch JSON, training_summary.json.
Prints formatted console table each epoch.
"""
import os, json, csv
from datetime import datetime
from typing import List, Dict, Any, Optional

CSV_COLUMNS=["epoch","failure_type","severity","reason","recommendation","timestamp"]
SEVERITY_ICONS={"CRITICAL":"🔴","HIGH":"🟠","MEDIUM":"🟡","LOW":"🟢"}

class FailureLogger:
    def __init__(self, reports_dir:str):
        self.reports_dir=reports_dir
        os.makedirs(reports_dir,exist_ok=True)
        self.csv_path=os.path.join(reports_dir,"failure_report.csv")
        self.all_events: List[Dict[str,Any]]=[]
        self.epoch_healthy: List[int]=[]; self.epoch_failed: List[int]=[]
        with open(self.csv_path,"w",newline="",encoding="utf-8") as f:
            csv.DictWriter(f,fieldnames=CSV_COLUMNS).writeheader()

    def log_epoch(self, epoch:int, events:List[Dict], logs:Dict[str,float],
                  gradient_norm:Optional[float]=None):
        ts=datetime.utcnow().isoformat(timespec="seconds")+"Z"
        for ev in events: ev["epoch"]=epoch; ev["timestamp"]=ts
        self._print(epoch,events,logs,gradient_norm)
        self._csv(events,ts)
        self._json(epoch,events,logs,gradient_norm,ts)
        (self.epoch_failed if events else self.epoch_healthy).append(epoch)
        self.all_events.extend(events)

    def write_summary(self, total_epochs:int, final_logs:Dict[str,float]):
        s={"total_epochs":total_epochs,"healthy_epochs":self.epoch_healthy,
           "failed_epochs":self.epoch_failed,"total_failures":len(self.all_events),
           "final_metrics":{k:round(float(v),6) for k,v in final_logs.items()},
           "failure_breakdown":self._breakdown(),"all_events":self.all_events,
           "generated_at":datetime.utcnow().isoformat(timespec="seconds")+"Z"}
        path=os.path.join(self.reports_dir,"training_summary.json")
        with open(path,"w",encoding="utf-8") as f: json.dump(s,f,indent=2)
        print(f"\n{'='*60}\n  Training complete.\n  Total failures: {len(self.all_events)}"
              f"  |  Healthy epochs: {len(self.epoch_healthy)}  |  Failed: {len(self.epoch_failed)}\n{'='*60}\n")

    def summary(self) -> Dict:
        return {"total_events":len(self.all_events),
                "healthy_epochs":self.epoch_healthy,
                "failed_epochs":self.epoch_failed,"csv_path":self.csv_path}

    def _print(self,epoch,events,logs,gn):
        tl=logs.get("loss","N/A"); vl=logs.get("val_loss","N/A")
        ta=logs.get("accuracy","N/A"); va=logs.get("val_accuracy","N/A")
        gns=f"{gn:.4f}" if gn is not None else "N/A"
        def fmt(v): return f"{v:.4f}" if isinstance(v,float) else str(v)
        print(f"\n{'─'*60}")
        print(f"  Epoch {epoch:>3}  |  loss={fmt(tl)}  val_loss={fmt(vl)}  acc={fmt(ta)}  val_acc={fmt(va)}  grad_norm={gns}")
        if not events:
            print("  Failures       : None ✅\n  Recommendation : Continue Training")
        else:
            for ev in sorted(events,key=lambda e:{"CRITICAL":0,"HIGH":1,"MEDIUM":2,"LOW":3}.get(e.get("severity","LOW"),3)):
                icon=SEVERITY_ICONS.get(ev.get("severity","LOW"),"⚪")
                print(f"  {icon} [{ev['severity']}] {ev['failure_type']}")
                print(f"     Cause  : {str(ev['reason'])[:80]}")
                print(f"     Fix    : {str(ev['recommendation'])[:80]}")
        print(f"{'─'*60}")

    def _csv(self,events,ts):
        if not events: return
        with open(self.csv_path,"a",newline="",encoding="utf-8") as f:
            w=csv.DictWriter(f,fieldnames=CSV_COLUMNS,extrasaction="ignore")
            for ev in events:
                row={col:ev.get(col,"") for col in CSV_COLUMNS}; row["timestamp"]=ts; w.writerow(row)

    def _json(self,epoch,events,logs,gn,ts):
        data={"epoch":epoch,"timestamp":ts,
              "metrics":{k:round(float(v),6) for k,v in logs.items()},
              "gradient_norm":round(float(gn),6) if gn else None,
              "failures":events,"healthy":len(events)==0}
        with open(os.path.join(self.reports_dir,f"epoch_{epoch:03d}.json"),"w",encoding="utf-8") as f:
            json.dump(data,f,indent=2)

    def _breakdown(self) -> Dict[str,int]:
        bd: Dict[str,int]={}
        for ev in self.all_events: ft=ev.get("failure_type","Unknown"); bd[ft]=bd.get(ft,0)+1
        return bd