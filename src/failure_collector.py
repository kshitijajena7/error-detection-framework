

import os, sys
import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from data_loader import CLASS_NAMES, PROJECT_ROOT
from model import load_trained_model, load_processed_data
from evaluate import get_predictions

RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")


def build_predictions_dataframe(probs, y_true):
    """
    Columns:
      sample_index      — row index into x_test array (to reload the image later)
      actual_label/class
      predicted_label/class
      confidence        — max softmax probability (top-1)
      margin            — top-1 prob minus top-2 prob  (used by Module 5 Ambiguous rule)
      correct           — boolean
      prob_<classname>  — one column per class (full 10-class softmax row)
    """
    preds       = np.argmax(probs, axis=1)
    confidences = np.max(probs, axis=1)
    sorted_p    = np.sort(probs, axis=1)[:, ::-1]
    margins     = sorted_p[:, 0] - sorted_p[:, 1]

    df = pd.DataFrame({
        "sample_index"    : np.arange(len(y_true)),
        "actual_label"    : y_true,
        "actual_class"    : [CLASS_NAMES[c] for c in y_true],
        "predicted_label" : preds,
        "predicted_class" : [CLASS_NAMES[c] for c in preds],
        "confidence"      : confidences,
        "margin"          : margins,
        "correct"         : (y_true == preds),
    })
    for i, name in enumerate(CLASS_NAMES):
        df[f"prob_{name}"] = probs[:, i]
    return df


def summarise_failures(df):
    total    = len(df)
    failures = (~df["correct"]).sum()
    correct  = total - failures
    print(f"\n── Failure Summary ──────────────────────")
    print(f"  Total test samples : {total}")
    print(f"  Correctly classified : {correct}  ({correct/total*100:.2f} %)")
    print(f"  Misclassified        : {failures} ({failures/total*100:.2f} %)")
    print(f"  Mean confidence on CORRECT   : {df.loc[ df['correct'],'confidence'].mean():.4f}")
    print(f"  Mean confidence on INCORRECT : {df.loc[~df['correct'],'confidence'].mean():.4f}")


def run_module_4(probs=None, y_true=None):
    if probs is None or y_true is None:
        _, _, _, _, x_test, y_test = load_processed_data()
        model = load_trained_model()
        probs, _ = get_predictions(model, x_test)
        y_true   = y_test.flatten()

    df = build_predictions_dataframe(probs, y_true)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, "predictions_full.csv")
    df.to_csv(path, index=False)
    print(f"Saved : results/predictions_full.csv  ({len(df)} rows)")
    summarise_failures(df)
    return df


if __name__ == "__main__":
    run_module_4()