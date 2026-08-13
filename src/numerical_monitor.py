"""
numerical_monitor.py - TF 2.10 Windows compatible.
Works after tf.config.run_functions_eagerly(True) is set in failure_detector.
"""
import numpy as np
import tensorflow as tf
from typing import List, Dict, Any

OVERFLOW_THRESHOLD  = 1e6
UNDERFLOW_THRESHOLD = 1e-30


class NumericalMonitor:

    def __init__(self):
        self.events     : List[Dict[str, Any]] = []
        self._summaries : List[Dict]           = []

    def check_epoch(self, epoch: int, model: tf.keras.Model) -> List[Dict]:
        all_weights = [np.array(w) for w in model.get_weights()]

        new = []
        has_nan = has_inf = has_over = has_under = False
        nan_layers = []; inf_layers = []

        wi = 0
        for layer in model.layers:
            n            = len(layer.weights)
            layer_arrays = all_weights[wi:wi + n]
            wi          += n
            for arr in layer_arrays:
                if np.any(np.isnan(arr)):
                    has_nan = True; nan_layers.append(layer.name)
                if np.any(np.isinf(arr)):
                    has_inf = True; inf_layers.append(layer.name)
                nz = np.abs(arr[arr != 0])
                if len(nz):
                    if np.any(nz > OVERFLOW_THRESHOLD):  has_over  = True
                    if np.any(nz < UNDERFLOW_THRESHOLD): has_under = True

        def ev(ft, sev, reason, rec):
            return {"epoch": epoch, "failure_type": ft,
                    "severity": sev, "reason": reason,
                    "recommendation": rec}

        if has_nan:
            new.append(ev("Numerical Overflow (NaN)", "CRITICAL",
                f"NaN in layers: {list(set(nan_layers))}",
                "Reduce LR immediately. Enable gradient clipping."))
        if has_inf:
            new.append(ev("Numerical Overflow (Inf)", "CRITICAL",
                f"Inf in layers: {list(set(inf_layers))}",
                "Enable clipnorm=1.0. Reduce learning rate."))
        if has_over and not has_nan and not has_inf:
            new.append(ev("Numerical Overflow", "HIGH",
                f"Weight magnitudes exceed {OVERFLOW_THRESHOLD}.",
                "Add L2 regularisation. Reduce learning rate."))
        if has_under:
            new.append(ev("Numerical Underflow", "MEDIUM",
                f"Weight magnitudes below {UNDERFLOW_THRESHOLD}.",
                "Check for dying ReLU. Review weight initialisation."))

        flat = np.concatenate([w.ravel() for w in all_weights])
        self._summaries.append({
            "epoch"  : epoch, "has_nan": bool(has_nan),
            "has_inf": bool(has_inf),
            "w_mean" : round(float(np.mean(flat)), 6),
            "w_std"  : round(float(np.std(flat)),  6),
        })

        self.events.extend(new)
        return new

    def summary(self) -> Dict:
        return {"epoch_summaries": self._summaries,
                "total_events": len(self.events),
                "events": self.events}