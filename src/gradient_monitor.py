"""
gradient_monitor.py - TF 2.10 Windows compatible.
Works after tf.config.run_functions_eagerly(True) is set in failure_detector.
"""
import numpy as np
import tensorflow as tf
from typing import List, Dict, Any, Optional

N_WARMUP           = 3
EXPLODE_FACTOR     = 10.0
VANISH_FACTOR      = 0.001
INSTABILITY_FACTOR = 3.0
PROBE_BATCH_SIZE   = 32


class GradientMonitor:

    def __init__(self, model: tf.keras.Model, n_warmup: int = N_WARMUP):
        self.model    = model
        self.n_warmup = n_warmup
        self.loss_fn  = tf.keras.losses.get(model.loss)

        self.epoch_norms : List[float]          = []
        self.events      : List[Dict[str, Any]] = []

        self._baseline_mean  : Optional[float] = None
        self._explode_thresh : Optional[float] = None
        self._vanish_thresh  : Optional[float] = None
        self._instab_thresh  : Optional[float] = None
        self._calibrated     : bool             = False

    def record_epoch(self, epoch: int,
                     x_probe: np.ndarray,
                     y_probe: np.ndarray) -> List[Dict]:
        norm = self._probe_norm(x_probe, y_probe)
        self.epoch_norms.append(norm)

        if epoch <= self.n_warmup:
            if epoch == self.n_warmup:
                self._calibrate()
            return []

        return self._detect(epoch, norm)

    def latest_norm(self) -> Optional[float]:
        return self.epoch_norms[-1] if self.epoch_norms else None

    def summary(self) -> Dict:
        return {
            "epoch_norms"   : [round(n, 6) for n in self.epoch_norms],
            "calibrated"    : self._calibrated,
            "baseline_mean" : round(self._baseline_mean, 6) if self._baseline_mean else None,
            "total_events"  : len(self.events),
            "events"        : self.events,
        }

    def _probe_norm(self, x: np.ndarray, y: np.ndarray) -> float:
        idx = np.random.choice(len(x), min(PROBE_BATCH_SIZE, len(x)), replace=False)
        xb  = tf.constant(x[idx], dtype=tf.float32)
        yb  = tf.constant(y[idx].flatten(), dtype=tf.int32)

        with tf.GradientTape() as tape:
            preds = self.model(xb, training=False)
            loss  = self.loss_fn(yb, preds)

        grads = tape.gradient(loss, self.model.trainable_variables)
        grads = [g for g in grads if g is not None]

        if not grads:
            return 0.0

        squared = [tf.reduce_sum(tf.square(g)) for g in grads]
        return float(tf.sqrt(tf.add_n(squared)).numpy())

    def _calibrate(self):
        base = float(np.mean(self.epoch_norms[:self.n_warmup]))
        self._baseline_mean  = base
        self._explode_thresh = base * EXPLODE_FACTOR
        self._vanish_thresh  = base * VANISH_FACTOR
        self._instab_thresh  = base * INSTABILITY_FACTOR
        self._calibrated     = True

    def _detect(self, epoch: int, norm: float) -> List[Dict]:
        evs  = []
        prev = self.epoch_norms[-2] if len(self.epoch_norms) >= 2 else norm

        if norm > self._explode_thresh:
            evs.append({"epoch": epoch, "failure_type": "Exploding Gradient",
                "severity": "HIGH",
                "reason": f"Norm {norm:.4f} > threshold {self._explode_thresh:.4f}",
                "recommendation": "Reduce learning rate. Add clipnorm=1.0."})
        elif norm < self._vanish_thresh:
            evs.append({"epoch": epoch, "failure_type": "Vanishing Gradient",
                "severity": "HIGH",
                "reason": f"Norm {norm:.6f} < threshold {self._vanish_thresh:.6f}",
                "recommendation": "Use residual connections. Check activations."})

        if abs(norm - prev) > self._instab_thresh and not evs:
            evs.append({"epoch": epoch, "failure_type": "Gradient Instability",
                "severity": "MEDIUM",
                "reason": f"Norm changed by {abs(norm-prev):.4f}",
                "recommendation": "Reduce learning rate. Add batch normalisation."})

        self.events.extend(evs)
        return evs