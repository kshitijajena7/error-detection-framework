"""
device_checker.py
Ensures model and data are configured consistently.
Detects dtype mismatches and device issues.
Dataset-independent.

FIXED: uint8 labels are perfectly valid for sparse_categorical_crossentropy
in TensorFlow — Keras auto-casts them internally. Only warn if labels are
a floating-point type, which is a genuine mistake.
"""
import numpy as np
import tensorflow as tf
from typing import List, Dict, Any


class DeviceChecker:

    def __init__(self):
        self.events  : List[Dict[str, Any]] = []
        self._checked: bool = False
        self._info   : Dict[str, Any] = {}

    def check(self,
              model   : tf.keras.Model,
              x_sample: np.ndarray,
              y_sample: np.ndarray) -> List[Dict[str, Any]]:
        """
        Run device and dtype checks once before training.
        x_sample, y_sample: small slices of actual training data.
        """
        self._checked = True
        gpus      = tf.config.list_physical_devices("GPU")
        gpu_count = len(gpus)

        self._info = {
            "gpu_count": gpu_count,
            "gpu_names": [g.name for g in gpus],
            "x_dtype"  : str(x_sample.dtype),
            "y_dtype"  : str(y_sample.dtype),
        }

        new_events = []
        new_events += self._check_x_dtype(x_sample)
        new_events += self._check_y_dtype(y_sample)
        new_events += self._check_gpu(gpu_count)
        new_events += self._check_multi_gpu(gpu_count)

        self.events.extend(new_events)
        return new_events

    def summary(self) -> Dict[str, Any]:
        return {
            "checked"     : self._checked,
            "device_info" : self._info,
            "total_events": len(self.events),
            "events"      : self.events,
        }

    # ── Rules ─────────────────────────────────────────────────────────────────
    def _check_x_dtype(self, x: np.ndarray) -> List[Dict]:
        """Input images must be float32 for the CNN."""
        if x.dtype != np.float32:
            return [self._event(
                "State & Device Mismatch", "HIGH",
                f"Input data dtype is {x.dtype}. Expected float32. "
                "TensorFlow will attempt auto-cast but this wastes memory.",
                "Normalise inputs: x = x.astype('float32') / 255.0")]
        return []

    def _check_y_dtype(self, y: np.ndarray) -> List[Dict]:
        """
        FIX: uint8, int32, int64 are ALL valid integer label types for
        sparse_categorical_crossentropy. TensorFlow casts them correctly.
        Only warn if labels are floating-point — that is a genuine mistake
        (e.g., accidentally passing one-hot probabilities as integer labels).
        """
        float_types = [np.float16, np.float32, np.float64]
        if any(y.dtype == ft for ft in float_types):
            return [self._event(
                "State & Device Mismatch", "HIGH",
                f"Label dtype is {y.dtype} (floating-point). "
                "sparse_categorical_crossentropy expects integer class indices.",
                "Cast labels to integers: y = y.astype('int32')")]
        # uint8 / int32 / int64 are all fine — no warning
        return []

    def _check_gpu(self, gpu_count: int) -> List[Dict]:
        if gpu_count == 0:
            return [self._event(
                "State & Device Mismatch", "LOW",
                "No GPU detected. Model will train on CPU. "
                "Training will be significantly slower.",
                "Install CUDA 11.2 + cuDNN 8.1, or use Google Colab GPU runtime.")]
        return []

    def _check_multi_gpu(self, gpu_count: int) -> List[Dict]:
        if gpu_count > 1:
            strategy = tf.distribute.get_strategy()
            if not isinstance(strategy, tf.distribute.MirroredStrategy):
                return [self._event(
                    "State & Device Mismatch", "MEDIUM",
                    f"{gpu_count} GPUs detected but MirroredStrategy not used. "
                    "Only one GPU will be utilised.",
                    "Wrap model build in: "
                    "with tf.distribute.MirroredStrategy().scope(): ...")]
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