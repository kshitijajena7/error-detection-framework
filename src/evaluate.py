

import os, sys, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report,
)

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from data_loader import CLASS_NAMES, PROJECT_ROOT
from model import load_trained_model, load_processed_data

FIGURES_DIR = os.path.join(PROJECT_ROOT, "results", "figures")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")


def get_predictions(model, x_test):
    """Returns (probs [N,10], preds [N])."""
    probs = model.predict(x_test, verbose=0)
    return probs, np.argmax(probs, axis=1)


def compute_metrics(y_true, y_pred):
    return {
        "accuracy"           : float(accuracy_score(y_true, y_pred)),
        "precision_macro"    : float(precision_score(y_true, y_pred, average="macro",    zero_division=0)),
        "recall_macro"       : float(recall_score   (y_true, y_pred, average="macro",    zero_division=0)),
        "f1_macro"           : float(f1_score        (y_true, y_pred, average="macro",    zero_division=0)),
        "precision_weighted" : float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall_weighted"    : float(recall_score   (y_true, y_pred, average="weighted", zero_division=0)),
        "f1_weighted"        : float(f1_score        (y_true, y_pred, average="weighted", zero_division=0)),
    }


def plot_confusion_matrix(y_true, y_pred, normalize=True):
    os.makedirs(FIGURES_DIR, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred)
    disp = cm.astype("float") / cm.sum(axis=1, keepdims=True) if normalize else cm

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(disp, annot=True, fmt=".2f" if normalize else "d",
                cmap="Blues", xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
                linewidths=0.5, ax=ax)
    ax.set_xlabel("Predicted Class", fontsize=12)
    ax.set_ylabel("Actual Class",    fontsize=12)
    ax.set_title("Confusion Matrix" + (" (row-normalised)" if normalize else " (raw counts)"),
                 fontsize=14)
    plt.xticks(rotation=45, ha="right"); plt.tight_layout()
    suffix = "normalised" if normalize else "raw"
    path = os.path.join(FIGURES_DIR, f"confusion_matrix_{suffix}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()
    print(f"Saved : results/figures/confusion_matrix_{suffix}.png")
    return cm


def plot_per_class_f1(y_true, y_pred):
    """Bar chart of per-class F1 — immediately shows which class is weakest."""
    os.makedirs(FIGURES_DIR, exist_ok=True)
    report = classification_report(y_true, y_pred,
                                   target_names=CLASS_NAMES, output_dict=True)
    f1s = [report[c]["f1-score"] for c in CLASS_NAMES]
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(CLASS_NAMES, f1s, color="#4C72B0", edgecolor="black")
    ax.bar_label(bars, fmt="%.3f", fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("F1 Score"); ax.set_title("Per-Class F1 Score")
    plt.xticks(rotation=45, ha="right"); plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "per_class_f1.png")
    plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()
    print(f"Saved : results/figures/per_class_f1.png")


def per_class_recall(cm):
    norm = cm.astype("float") / cm.sum(axis=1, keepdims=True)
    return dict(zip(CLASS_NAMES, np.diag(norm).tolist()))


def save_metrics(metrics, report_text, recalls):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "evaluation_metrics.json"), "w") as f:
        json.dump({"overall": metrics, "per_class_recall": recalls}, f, indent=2)
    with open(os.path.join(RESULTS_DIR, "classification_report.txt"), "w") as f:
        f.write(report_text)
    print("Saved : results/evaluation_metrics.json")
    print("Saved : results/classification_report.txt")


def run_module_3(model=None):
    _, _, _, _, x_test, y_test = load_processed_data()
    if model is None:
        model = load_trained_model()

    probs, preds = get_predictions(model, x_test)
    y_true = y_test.flatten()

    metrics = compute_metrics(y_true, preds)
    print("\n── Overall Metrics ──────────────────────")
    for k, v in metrics.items():
        print(f"  {k:25s}: {v:.4f}")

    report = classification_report(y_true, preds, target_names=CLASS_NAMES, digits=4)
    print("\n── Per-Class Report ─────────────────────")
    print(report)

    cm = plot_confusion_matrix(y_true, preds, normalize=True)
    plot_confusion_matrix(y_true, preds, normalize=False)
    plot_per_class_f1(y_true, preds)
    recalls = per_class_recall(cm)
    save_metrics(metrics, report, recalls)
    return probs, preds, y_true


if __name__ == "__main__":
    run_module_3()