"""
loss_monitor.py — Detects Loss Divergence, Oscillation, No Convergence, Overfitting.
Dataset-independent.
"""
import numpy as np
from typing import List, Dict, Any, Optional
 
DIVERGE_PATIENCE=5; OSCILLATION_MIN=4; NO_CONVERGE_EPOCH=10
NO_CONVERGE_ACC=0.30; OVERFIT_GAP=0.15
 
class LossMonitor:
    def __init__(self):
        self.train_losses: List[float]=[]; self.val_losses: List[float]=[]
        self.train_accs:   List[float]=[]; self.val_accs:   List[float]=[]
        self.events: List[Dict[str,Any]]=[]
 
    def record_epoch(self, epoch:int, logs:Dict[str,float]) -> List[Dict]:
        tl=float(logs.get("loss",0)); vl=float(logs.get("val_loss",0))
        ta=float(logs.get("accuracy",0)); va=float(logs.get("val_accuracy",0))
        self.train_losses.append(tl); self.val_losses.append(vl)
        self.train_accs.append(ta);   self.val_accs.append(va)
        new=[]; new+=self._diverge(epoch,tl); new+=self._oscillate(epoch)
        new+=self._no_converge(epoch,ta); new+=self._overfit(epoch,tl,vl)
        self.events.extend(new); return new
 
    def summary(self) -> Dict:
        return {"train_losses":[round(v,6) for v in self.train_losses],
                "val_losses":  [round(v,6) for v in self.val_losses],
                "train_accs":  [round(v,6) for v in self.train_accs],
                "val_accs":    [round(v,6) for v in self.val_accs],
                "total_events":len(self.events),"events":self.events}
 
    def latest(self) -> Dict:
        return {"train_loss":self.train_losses[-1] if self.train_losses else None,
                "val_loss":  self.val_losses[-1]   if self.val_losses   else None,
                "train_accuracy":self.train_accs[-1] if self.train_accs else None,
                "val_accuracy":  self.val_accs[-1]   if self.val_accs   else None}
 
    def _e(self,epoch,ft,sev,reason,rec):
        return {"epoch":epoch,"failure_type":ft,"severity":sev,"reason":reason,"recommendation":rec}
 
    def _diverge(self,epoch,tl):
        if len(self.train_losses)<DIVERGE_PATIENCE+1: return []
        recent=self.train_losses[-DIVERGE_PATIENCE:]
        diffs=[recent[i+1]-recent[i] for i in range(len(recent)-1)]
        if all(d>0 for d in diffs):
            return [self._e(epoch,"Loss Divergence","HIGH",
                f"Training loss rose for {DIVERGE_PATIENCE} consecutive epochs. "
                f"Last values: {[round(v,4) for v in recent]}",
                "Reduce learning rate. Check data normalisation. Enable gradient clipping.")]
        return []
 
    def _oscillate(self,epoch):
        if len(self.val_losses)<OSCILLATION_MIN: return []
        deltas=np.diff(self.val_losses[-OSCILLATION_MIN:])
        sign_changes=int(np.sum(np.diff(np.sign(deltas))!=0))
        std_d=float(np.std(deltas))
        if sign_changes>=OSCILLATION_MIN-2 and std_d>0.05:
            return [self._e(epoch,"Loss Oscillation","MEDIUM",
                f"Validation loss oscillating: {sign_changes} sign changes, std={std_d:.4f}",
                "Reduce learning rate. Use LR scheduling. Increase batch size.")]
        return []
 
    def _no_converge(self,epoch,ta):
        if epoch==NO_CONVERGE_EPOCH and ta<NO_CONVERGE_ACC:
            return [self._e(epoch,"No Convergence","HIGH",
                f"Training accuracy {ta:.2%} < {NO_CONVERGE_ACC:.0%} after {NO_CONVERGE_EPOCH} epochs.",
                "Check data pipeline. Try larger initial LR. Verify model architecture.")]
        return []
 
    def _overfit(self,epoch,tl,vl):
        gap=vl-tl
        if gap>OVERFIT_GAP and epoch>5:
            return [self._e(epoch,"Overfitting Signal","MEDIUM",
                f"val_loss({vl:.4f}) - train_loss({tl:.4f}) = {gap:.4f} > threshold {OVERFIT_GAP}",
                "Increase dropout. Add L2 regularisation. Use data augmentation.")]
        return []
 