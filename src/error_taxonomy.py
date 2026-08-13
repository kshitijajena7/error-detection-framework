

import os, sys, json
import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from data_loader import CLASS_NAMES, PROJECT_ROOT

RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")

HIGH_CONF_THRESHOLD   = 0.70
LOW_CONF_THRESHOLD    = 0.40
AMBIGUOUS_THRESHOLD   = 0.15    # top-1 minus top-2 probability
HARD_CLASS_STD_BELOW  = 1.0     # classes whose recall is >1 std below mean


SIMILAR_PAIRS = {
    frozenset({"cat",      "dog"}),
    frozenset({"deer",     "horse"}),
    frozenset({"automobile","truck"}),
    frozenset({"airplane", "bird"}),
    frozenset({"ship",     "airplane"}),
}

CATEGORY_NAMES = [
    "Similar Object Error",
    "High Confidence Wrong Prediction",
    "Low Confidence Error",
    "Ambiguous Image Error",
    "Rare Class Error",
    "Background Confusion Error",
]


def identify_hard_classes(per_class_recall):
    recalls  = np.array(list(per_class_recall.values()))
    mean, sd = recalls.mean(), recalls.std()
    cutoff   = mean - HARD_CLASS_STD_BELOW * sd
    hard     = {n for n, r in per_class_recall.items() if r < cutoff}
    print(f"  Hard classes (recall > {HARD_CLASS_STD_BELOW} SD below mean): "
          f"{sorted(hard) if hard else 'none'}")
    return hard


def categorise(row, hard_classes):
    pair = frozenset({row["actual_class"], row["predicted_class"]})
    if pair in SIMILAR_PAIRS:                            return "Similar Object Error"
    if row["confidence"] >= HIGH_CONF_THRESHOLD:         return "High Confidence Wrong Prediction"
    if row["confidence"] <  LOW_CONF_THRESHOLD:          return "Low Confidence Error"
    if row["margin"]     <  AMBIGUOUS_THRESHOLD:         return "Ambiguous Image Error"
    if row["actual_class"] in hard_classes:              return "Rare Class Error"
    return "Background Confusion Error"


def run_module_5():
    # Load Module 4 output
    pred_path = os.path.join(RESULTS_DIR, "predictions_full.csv")
    if not os.path.exists(pred_path):
        raise FileNotFoundError("Run Module 4 first: python src/failure_collector.py")
    df = pd.read_csv(pred_path)

   
    met_path = os.path.join(RESULTS_DIR, "evaluation_metrics.json")
    if not os.path.exists(met_path):
        raise FileNotFoundError("Run Module 3 first: python src/evaluate.py")
    with open(met_path) as f:
        per_class_recall = json.load(f)["per_class_recall"]

    failures     = df.loc[~df["correct"]].copy()
    hard_classes = identify_hard_classes(per_class_recall)

    failures["error_category"] = failures.apply(
        lambda r: categorise(r, hard_classes), axis=1)

    total = len(failures)
    print(f"\n── Error Category Distribution ({total} failures) ─────")
    counts = failures["error_category"].value_counts()
    for cat in CATEGORY_NAMES:
        c = counts.get(cat, 0)
        print(f"  {cat:38s}: {c:5d}  ({c/total*100:5.2f} %)")

    # Save
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out = os.path.join(RESULTS_DIR, "categorised_failures.csv")
    failures.to_csv(out, index=False)
    print(f"\nSaved : results/categorised_failures.csv  ({len(failures)} rows)")
    return failures


if __name__ == "__main__":
    run_module_5()