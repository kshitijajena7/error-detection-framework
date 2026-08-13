"""
failure_detector.py - Final fix for TF 2.10 Windows.

ROOT CAUSE HISTORY:
  Attempt 1: No fix          → NotImplementedError: numpy() in graph mode
  Attempt 2: init_scope      → Still NotImplementedError
  Attempt 3: run_functions_eagerly(True) → ValueError: Unknown variable
  Attempt 4: run_functions_eagerly + recompile → TypeError: NoneType not callable

FINAL FIX:
  Use model.compile(run_eagerly=True) ONLY.
  DO NOT call tf.config.run_functions_eagerly(True).

  run_eagerly=True on compile() makes THIS model's training loop run
  in eager mode without touching global TF state. The train_function
  is properly rebuilt by compile() so it is never None.
  All callbacks including on_epoch_end get full .numpy() access.
"""

import os
import sys
import numpy as np
import tensorflow as tf
from typing import List, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gradient_monitor       import GradientMonitor
from loss_monitor           import LossMonitor
from numerical_monitor      import NumericalMonitor
from hyperparameter_checker import HyperparameterChecker
from device_checker         import DeviceChecker
from failure_logger         import FailureLogger


class FailureDetectorCallback(tf.keras.callbacks.Callback):

    def __init__(self,
                 x_probe              : np.ndarray,
                 y_probe              : np.ndarray,
                 class_names          : List[str],
                 project_root         : str,
                 batch_size           : int = 32,
                 last_conv_layer_name : str = "last_conv_layer"):
        super().__init__()
        self.x_probe      = x_probe
        self.y_probe      = y_probe
        self.class_names  = class_names
        self.batch_size   = batch_size
        self.last_conv    = last_conv_layer_name
        self._reports_dir = os.path.join(project_root, "results", "failure_reports")
        self._last_logs   = {}

        self.grad_mon    : Optional[GradientMonitor]        = None
        self.loss_mon    : Optional[LossMonitor]            = None
        self.num_mon     : Optional[NumericalMonitor]       = None
        self.hp_checker  : Optional[HyperparameterChecker] = None
        self.dev_checker : Optional[DeviceChecker]         = None
        self.logger      : Optional[FailureLogger]         = None

    # def on_train_begin(self, logs=None):
    #     # ── THE CORRECT FIX ───────────────────────────────────────────────────
    #     # Recompile the model with run_eagerly=True.
    #     #
    #     # This is different from tf.config.run_functions_eagerly(True):
    #     #   - run_functions_eagerly(True) = global flag, breaks train_function
    #     #   - compile(run_eagerly=True)   = per-model flag, train_function
    #     #     is properly rebuilt by compile(), never becomes None
    #     #
    #     # Effect: the entire training loop for this model runs in Python
    #     # eager mode. on_epoch_end has full .numpy() access. No graph mode.
    #     # ─────────────────────────────────────────────────────────────────────
    #     try:
    #         old_opt    = self.model.optimizer
    #         opt_config = old_opt.get_config()
    #         new_opt    = old_opt.__class__.from_config(opt_config)
    #         self.model.compile(
    #             optimizer  = new_opt,
    #             loss       = self.model.loss,
    #             metrics    = ['accuracy'],
    #             run_eagerly= True          # KEY: eager training loop
    #         )
    #         print("[INFO] Model recompiled with run_eagerly=True.")
    #     except Exception as e:
    #         print(f"[WARN] Recompile failed: {e}")

    #     os.makedirs(self._reports_dir, exist_ok=True)

    #     self.grad_mon    = GradientMonitor(self.model)
    #     self.loss_mon    = LossMonitor()
    #     self.num_mon     = NumericalMonitor()
    #     self.hp_checker  = HyperparameterChecker()
    #     self.dev_checker = DeviceChecker()
    #     self.logger      = FailureLogger(self._reports_dir)

    #     print("\n" + "=" * 60)
    #     print("  Failure Detection Framework - ACTIVE")
    #     print("=" * 60)

    #     hp_events  = self.hp_checker.check(self.model, self.batch_size)
    #     dev_events = self.dev_checker.check(self.model, self.x_probe, self.y_probe)
    #     startup    = hp_events + dev_events

    #     if startup:
    #         print(f"  [!] {len(startup)} pre-training issue(s) detected:")
    #         for ev in startup:
    #             print(f"      [{ev['severity']}] {ev['failure_type']}: "
    #                   f"{str(ev['reason'])[:65]}")
    #     else:
    #         print("  [OK] Pre-training checks passed.")
    #     print("=" * 60 + "\n")

    #     self.logger.log_epoch(0, startup, {}, None)




def on_train_begin(self, logs=None):
    # """
    # Initialize all failure-detection monitors.

    # IMPORTANT:
    # Do NOT compile or recompile the model here.
    # The model is already compiled in model.py with
    # run_eagerly=True before model.fit() is called.
    # """

    os.makedirs(self._reports_dir, exist_ok=True)

    # Initialize monitors
    self.grad_mon = GradientMonitor(self.model)
    self.loss_mon = LossMonitor()
    self.num_mon = NumericalMonitor()
    self.hp_checker = HyperparameterChecker()
    self.dev_checker = DeviceChecker()
    self.logger = FailureLogger(self._reports_dir)

    print("\n" + "=" * 60)
    print("  Failure Detection Framework - ACTIVE")
    print("=" * 60)

    # Pre-training checks
    hp_events = self.hp_checker.check(
        self.model,
        self.batch_size
    )

    dev_events = self.dev_checker.check(
        self.model,
        self.x_probe,
        self.y_probe
    )

    startup = hp_events + dev_events

    if startup:
        print(f"  [!] {len(startup)} pre-training issue(s) detected:")

        for ev in startup:
            print(
                f"      [{ev['severity']}] "
                f"{ev['failure_type']}: "
                f"{str(ev['reason'])[:65]}"
            )
    else:
        print("  [OK] Pre-training checks passed.")

    print("=" * 60 + "\n")

    self.logger.log_epoch(
        0,
        startup,
        {},
        None
    )





    def on_epoch_end(self, epoch, logs=None):
        # run_eagerly=True guarantees this always runs in eager mode
        # .numpy() is safe on every tensor here
        logs            = logs or {}
        self._last_logs = logs
        ep              = epoch + 1
        all_events      = []

        g_ev = self.grad_mon.record_epoch(ep, self.x_probe, self.y_probe)
        all_events.extend(g_ev)

        n_ev = self.num_mon.check_epoch(ep, self.model)
        all_events.extend(n_ev)

        l_ev = self.loss_mon.record_epoch(ep, logs)
        all_events.extend(l_ev)

        self.logger.log_epoch(
            epoch         = ep,
            events        = all_events,
            logs          = logs,
            gradient_norm = self.grad_mon.latest_norm(),
        )

    def on_train_end(self, logs=None):
        self.logger.write_summary(
            len(self.loss_mon.train_losses), self._last_logs)

    def get_full_summary(self) -> dict:
        return {
            "gradient"        : self.grad_mon.summary()    if self.grad_mon    else {},
            "loss"            : self.loss_mon.summary()    if self.loss_mon    else {},
            "numerical"       : self.num_mon.summary()     if self.num_mon     else {},
            "hyperparameters" : self.hp_checker.summary()  if self.hp_checker  else {},
            "device"          : self.dev_checker.summary() if self.dev_checker else {},
            "logger"          : self.logger.summary()      if self.logger      else {},
        }