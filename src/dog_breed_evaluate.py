"""
dog_breed_evaluate.py

Evaluation module for Dog Breed Classification project.

Generates:
- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix
- Classification Report
- Per-class F1 graph
- Per-class Recall graph
"""

import os
import json
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

import tensorflow as tf


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATA_DIR = os.path.join(
    PROJECT_ROOT,
    "data",
    "dog_processed"
)

MODEL_PATH = os.path.join(
    PROJECT_ROOT,
    "models",
    "dog_breed_cnn.h5"
)

RESULT_DIR = os.path.join(
    PROJECT_ROOT,
    "results"
)

FIG_DIR = os.path.join(
    RESULT_DIR,
    "figures",
    "dog_breeds"
)

os.makedirs(FIG_DIR, exist_ok=True)


# ============================================================
# CLASSES
# ============================================================

CLASS_NAMES = [
    "Beagle",
    "Boxer",
    "Bulldog",
    "Dachshund",
    "German_Shepherd",
    "Golden_Retriever",
    "Labrador_Retriever",
    "Poodle",
    "Rottweiler",
    "Yorkshire_Terrier"
]


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    print("\n[INFO] Loading processed dog breed data...")

    x_test = np.load(
        os.path.join(DATA_DIR, "x_test.npy")
    )

    y_test = np.load(
        os.path.join(DATA_DIR, "y_test.npy")
    )

    print(
        f"[INFO] Test samples: {len(x_test)}"
    )

    return x_test, y_test.flatten()



# ============================================================
# LOAD MODEL
# ============================================================

def load_model():

    print("\n[INFO] Loading trained model...")

    model = tf.keras.models.load_model(
        MODEL_PATH
    )

    print("[INFO] Model loaded")

    return model



# ============================================================
# PREDICTIONS
# ============================================================

def predict(model, x_test):

    print("\n[INFO] Generating predictions...")

    probabilities = model.predict(
        x_test,
        verbose=1
    )

    predictions = np.argmax(
        probabilities,
        axis=1
    )

    return probabilities, predictions



# ============================================================
# METRICS
# ============================================================

def calculate_metrics(y_true, y_pred):

    metrics = {

        "accuracy":
        float(
            accuracy_score(
                y_true,
                y_pred
            )
        ),

        "precision_macro":
        float(
            precision_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0
            )
        ),

        "recall_macro":
        float(
            recall_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0
            )
        ),

        "f1_macro":
        float(
            f1_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0
            )
        )

    }

    return metrics



# ============================================================
# CONFUSION MATRIX
# ============================================================

def create_confusion_matrix(
        y_true,
        y_pred):

    print(
        "\n[INFO] Creating confusion matrix..."
    )

    cm = confusion_matrix(
        y_true,
        y_pred
    )


    plt.figure(
        figsize=(12,10)
    )


    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES
    )


    plt.xlabel(
        "Predicted Breed"
    )

    plt.ylabel(
        "Actual Breed"
    )

    plt.title(
        "Dog Breed Confusion Matrix"
    )

    plt.xticks(
        rotation=45,
        ha="right"
    )


    path = os.path.join(
        FIG_DIR,
        "dog_breed_confusion_matrix.png"
    )


    plt.tight_layout()

    plt.savefig(
        path,
        dpi=150
    )

    plt.close()


    print(
        "[SAVED]",
        path
    )

    return cm



# ============================================================
# PER CLASS F1
# ============================================================

def create_f1_chart(
        y_true,
        y_pred):

    report = classification_report(
        y_true,
        y_pred,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0
    )


    scores = [
        report[c]["f1-score"]
        for c in CLASS_NAMES
    ]


    plt.figure(
        figsize=(12,5)
    )


    plt.bar(
        CLASS_NAMES,
        scores
    )


    plt.ylabel(
        "F1 Score"
    )

    plt.title(
        "Per Breed F1 Score"
    )

    plt.xticks(
        rotation=45,
        ha="right"
    )


    path=os.path.join(
        FIG_DIR,
        "dog_breed_f1_score.png"
    )


    plt.tight_layout()

    plt.savefig(
        path,
        dpi=150
    )

    plt.close()


    print(
        "[SAVED]",
        path
    )



# ============================================================
# SAVE REPORT
# ============================================================

def save_results(
        metrics,
        report):


    json_path=os.path.join(
        RESULT_DIR,
        "dog_breed_evaluation_metrics.json"
    )


    with open(
        json_path,
        "w"
    ) as f:

        json.dump(
            metrics,
            f,
            indent=4
        )


    txt_path=os.path.join(
        RESULT_DIR,
        "dog_breed_classification_report.txt"
    )


    with open(
        txt_path,
        "w"
    ) as f:

        f.write(report)



    print(
        "[SAVED]",
        json_path
    )

    print(
        "[SAVED]",
        txt_path
    )



# ============================================================
# MAIN
# ============================================================

def main():

    print("="*70)
    print("DOG BREED MODEL EVALUATION")
    print("="*70)


    x_test, y_test = load_data()


    model = load_model()


    probabilities, predictions = predict(
        model,
        x_test
    )


    metrics = calculate_metrics(
        y_test,
        predictions
    )


    print("\n========== RESULTS ==========")

    for k,v in metrics.items():

        print(
            f"{k:20s}: {v:.4f}"
        )


    report = classification_report(
        y_test,
        predictions,
        target_names=CLASS_NAMES,
        digits=4
    )


    print("\n",report)


    create_confusion_matrix(
        y_test,
        predictions
    )


    create_f1_chart(
        y_test,
        predictions
    )


    save_results(
        metrics,
        report
    )


    print("\n")
    print("="*70)
    print("DOG BREED EVALUATION COMPLETED")
    print("="*70)



if __name__ == "__main__":

    main()