"""
hyperparameter_checker.py
Evaluates model configuration ONCE at the start of training.
Checks learning rate range, batch size, optimizer/loss compatibility.
Dataset-independent.

FIXED: Loss name extraction now handles:
  - String:   model.loss == "sparse_categorical_crossentropy"
  - Function: model.loss == <function sparse_categorical_crossentropy at 0x...>
  - Object:   model.loss == SparseCategoricalCrossentropy(...)
"""
import tensorflow as tf
from typing import List, Dict, Any

LR_MIN  = 1e-5
LR_MAX  = 1e-1
BATCH_MIN = 8
BATCH_MAX = 512

GOOD_OPTIMIZERS = {"adam", "rmsprop", "sgd", "adamw", "nadam"}
GOOD_LOSSES     = {
    "sparse_categorical_crossentropy",
    "categorical_crossentropy",
    "sparsecategoricalcrossentropy",   # Keras sometimes omits underscores
    "categoricalcrossentropy",
}


def _extract_loss_name(model_loss) -> str:
    """
    Safely extract a normalised loss name string from whatever
    tf.keras stores in model.loss after compile().

    model.loss can be:
      • a plain string  → "sparse_categorical_crossentropy"
      • a Python function object → <function sparse_categorical_crossentropy ...>
      • a Keras Loss instance   → SparseCategoricalCrossentropy object
    """
    if isinstance(model_loss, str):
        return model_loss.lower().replace(" ", "_")

    # Function objects have __name__
    if hasattr(model_loss, "__name__"):
        return model_loss.__name__.lower()

    # Keras Loss class instances have .name or class name
    if hasattr(model_loss, "name"):
        return model_loss.name.lower()

    # Last resort: use the class name
    return type(model_loss).__name__.lower()


class HyperparameterChecker:

    def __init__(self):
        self.events  : List[Dict[str, Any]] = []
        self._checked: bool = False
        self._config : Dict[str, Any] = {}

    def check(self, model: tf.keras.Model, batch_size: int) -> List[Dict[str, Any]]:
        """Run all checks. Call once before training starts."""
        self._checked = True
        opt_cfg  = model.optimizer.get_config()
        opt_name = opt_cfg.get("name", "unknown").lower()

        # FIX: use _extract_loss_name instead of assuming model.loss is a string
        loss_name = _extract_loss_name(model.loss)

        lr = float(opt_cfg.get("learning_rate", 0))

        self._config = {
            "optimizer"    : opt_name,
            "loss"         : loss_name,
            "learning_rate": lr,
            "batch_size"   : batch_size,
            "clipnorm"     : opt_cfg.get("clipnorm"),
            "clipvalue"    : opt_cfg.get("clipvalue"),
        }

        new_events = []
        new_events += self._check_lr(lr)
        new_events += self._check_batch(batch_size)
        new_events += self._check_optimizer(opt_name)
        new_events += self._check_loss(loss_name)
        new_events += self._check_clipping(opt_cfg)
        self.events.extend(new_events)
        return new_events

    def summary(self) -> Dict[str, Any]:
        return {
            "checked"      : self._checked,
            "config"       : self._config,
            "total_events" : len(self.events),
            "events"       : self.events,
        }

    # ── Rules ─────────────────────────────────────────────────────────────────
    def _check_lr(self, lr: float) -> List[Dict]:
        if lr > LR_MAX:
            return [self._event("Hyperparameter Misconfiguration", "HIGH",
                f"Learning rate {lr} exceeds recommended maximum {LR_MAX}.",
                f"Reduce learning rate to range [{LR_MIN}, {LR_MAX}].")]
        if lr < LR_MIN:
            return [self._event("Hyperparameter Misconfiguration", "MEDIUM",
                f"Learning rate {lr} is below recommended minimum {LR_MIN}.",
                "Increase learning rate or use a warmup schedule.")]
        return []

    def _check_batch(self, batch_size: int) -> List[Dict]:
        if batch_size < BATCH_MIN:
            return [self._event("Hyperparameter Misconfiguration", "MEDIUM",
                f"Batch size {batch_size} is very small (< {BATCH_MIN}).",
                "Increase batch size for more stable gradient estimates.")]
        if batch_size > BATCH_MAX:
            return [self._event("Hyperparameter Misconfiguration", "LOW",
                f"Batch size {batch_size} is large (> {BATCH_MAX}).",
                "Consider smaller batch with proportionally higher LR.")]
        return []

    def _check_optimizer(self, opt_name: str) -> List[Dict]:
        if opt_name not in GOOD_OPTIMIZERS:
            return [self._event("Hyperparameter Misconfiguration", "LOW",
                f"Optimizer '{opt_name}' is non-standard for classification.",
                f"Consider: {sorted(GOOD_OPTIMIZERS)}.")]
        return []

    def _check_loss(self, loss_name: str) -> List[Dict]:
        # Normalise for comparison: remove underscores + lowercase
        normalised = loss_name.replace("_", "").lower()
        good_normalised = {l.replace("_", "").lower() for l in GOOD_LOSSES}
        if normalised not in good_normalised:
            return [self._event("Hyperparameter Misconfiguration", "HIGH",
                f"Loss '{loss_name}' may not suit multi-class image classification.",
                "Use sparse_categorical_crossentropy (integer labels) or "
                "categorical_crossentropy (one-hot labels).")]
        return []

    def _check_clipping(self, opt_cfg: Dict) -> List[Dict]:
        if opt_cfg.get("clipnorm") is None and opt_cfg.get("clipvalue") is None:
            return [self._event("Hyperparameter Misconfiguration", "LOW",
                "No gradient clipping configured. Exploding gradients will not be "
                "automatically limited.",
                "Consider adding clipnorm=1.0 to your optimizer for safety.")]
        return []

    @staticmethod
    def _event(failure_type, severity, reason, recommendation):
        return {
            "epoch"         : 0,
            "failure_type"  : failure_type,
            "severity"      : severity,
            "reason"        : reason,
            "recommendation": recommendation,
        }