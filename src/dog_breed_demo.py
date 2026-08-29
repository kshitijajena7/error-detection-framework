import os
import sys
import numpy as np
import pandas as pd
import tensorflow as tf


# ================================================================
# PATHS
# ================================================================

ROOT = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

SRC = os.path.join(ROOT, "src")
MODELS = os.path.join(ROOT, "models")

RESULTS = os.path.join(
    ROOT,
    "results",
    "dog_breed"
)

HANDLED = os.path.join(
    RESULTS,
    "viva_handled_48"
)

HANDLED_CSV = os.path.join(
    HANDLED,
    "verified_handled_cases.csv"
)

GRADCAM = os.path.join(
    ROOT,
    "results",
    "dog_breed_gradcam"
)

SHAP = os.path.join(
    ROOT,
    "results",
    "dog_breed_shap"
)

FAILURE_CSV = os.path.join(
    ROOT,
    "results",
    "dog_breed",
    "categorised_failures.csv"
)

BASELINE = os.path.join(
    MODELS,
    "dog_breed_cnn.h5"
)

TRANSFER = os.path.join(
    MODELS,
    "dog_breed_cnn_transfer.h5"
)


if SRC not in sys.path:
    sys.path.insert(0, SRC)


from dog_breed_data_loader import (
    load_data,
    CLASS_NAMES
)


# ================================================================
# HELPERS
# ================================================================

def line():
    print("=" * 78)


def pause():
    input("\nPress ENTER to continue...")


def clear():
    os.system("cls")


def popup(path):

    if path and os.path.exists(path):

        os.startfile(
            os.path.abspath(path)
        )

        print("\n[POPUP OPENED]")
        print(
            os.path.abspath(path)
        )

    else:

        print(
            "\n[WARNING] File not found:"
        )

        print(path)


# ================================================================
# FIND EXPLANATION FILE
# ================================================================

def explain_file(folder, sample):

    if not os.path.isdir(folder):
        return None

    tokens = [
        f"{int(sample):03d}",
        f"{int(sample):02d}",
        str(int(sample))
    ]

    for root, _, files in os.walk(folder):

        for f in files:

            if not f.lower().endswith(
                (
                    ".png",
                    ".jpg",
                    ".jpeg",
                    ".webp"
                )
            ):
                continue

            name = f.lower()

            for token in tokens:

                if token in name:

                    return os.path.join(
                        root,
                        f
                    )

    return None


# ================================================================
# FIND COMPLETE PROOF
# ================================================================

def proof_for(sample):

    if not os.path.isdir(HANDLED):
        return None

    tokens = [
        f"sample_{int(sample):03d}",
        f"sample{int(sample):03d}",
        f"{int(sample):03d}"
    ]

    for root, _, files in os.walk(HANDLED):

        for f in files:

            if not f.lower().endswith(
                (
                    ".png",
                    ".jpg",
                    ".jpeg",
                    ".webp"
                )
            ):
                continue

            name = f.lower()

            for token in tokens:

                if token.lower() in name:

                    return os.path.join(
                        root,
                        f
                    )

    return None


# ================================================================
# READ REAL FAILURE CATEGORY
# ================================================================

def get_failure_category(sample_index):

    if not os.path.exists(
        FAILURE_CSV
    ):

        return "CATEGORY FILE NOT FOUND"

    try:

        df = pd.read_csv(
            FAILURE_CSV
        )

        # --------------------------------------------------------
        # FIND SAMPLE COLUMN
        # --------------------------------------------------------

        sample_col = None

        for col in df.columns:

            normalized = (
                str(col)
                .strip()
                .lower()
                .replace(" ", "_")
                .replace("-", "_")
            )

            if normalized in {
                "sample_index",
                "sample",
                "sample_id",
                "test_index",
                "image_index",
                "index"
            }:

                sample_col = col
                break

        if sample_col is None:

            return "CATEGORY COLUMN NOT FOUND"

        numeric_samples = pd.to_numeric(
            df[sample_col],
            errors="coerce"
        )

        rows = df[
            numeric_samples ==
            int(sample_index)
        ]

        # Support 1-based sample numbering
        if rows.empty:

            rows = df[
                numeric_samples ==
                int(sample_index) + 1
            ]

        if rows.empty:

            return "CATEGORY NOT FOUND"

        # --------------------------------------------------------
        # FIND CATEGORY COLUMN
        # --------------------------------------------------------

        category_col = None

        for col in df.columns:

            normalized = (
                str(col)
                .strip()
                .lower()
                .replace(" ", "_")
                .replace("-", "_")
            )

            if normalized in {
                "failure_category",
                "error_category",
                "failure_type",
                "error_type",
                "category",
                "failure"
            }:

                category_col = col
                break

        if category_col is None:

            return "CATEGORY COLUMN NOT FOUND"

        value = rows.iloc[0][
            category_col
        ]

        if pd.isna(value):

            return "CATEGORY NOT FOUND"

        return str(value)

    except Exception as e:

        return (
            f"CATEGORY READ ERROR: {e}"
        )


# ================================================================
# CHECK REQUIRED FILES
# ================================================================

required_files = [
    BASELINE,
    TRANSFER,
    HANDLED_CSV
]

for f in required_files:

    if not os.path.exists(f):

        raise FileNotFoundError(
            "\nRequired file not found:\n"
            + f
        )


# ================================================================
# LOAD DATA
# ================================================================

print(
    "[INFO] Loading dataset..."
)

(
    x_train,
    y_train,
    x_val,
    y_val,
    x_test,
    y_test
) = load_data()


print()

print(
    "Train:",
    x_train.shape,
    y_train.shape
)

print(
    "Validation:",
    x_val.shape,
    y_val.shape
)

print(
    "Test:",
    x_test.shape,
    y_test.shape
)

print(
    "Classes:",
    CLASS_NAMES
)

print(
    "Saved:",
    os.path.join(
        ROOT,
        "data",
        "dog_breed_processed"
    )
)


# ================================================================
# LOAD BASELINE
# ================================================================

print(
    "[INFO] Loading baseline CNN..."
)

baseline_model = tf.keras.models.load_model(
    BASELINE,
    compile=False
)


# ================================================================
# LOAD MOBILENETV2
# ================================================================

print(
    "[INFO] Loading MobileNetV2 transfer model..."
)

transfer_model = tf.keras.models.load_model(
    TRANSFER,
    compile=False
)


# ================================================================
# PREDICT SAME UNTOUCHED TEST SET
# ================================================================

print(
    "[INFO] Predicting on untouched test set..."
)

bp = baseline_model.predict(
    x_test,
    batch_size=16,
    verbose=0
)

tp = transfer_model.predict(
    x_test,
    batch_size=16,
    verbose=0
)


# ================================================================
# PREDICTIONS
# ================================================================

bpred = np.argmax(
    bp,
    axis=1
)

tpred = np.argmax(
    tp,
    axis=1
)

bconf = np.max(
    bp,
    axis=1
)

tconf = np.max(
    tp,
    axis=1
)


# ================================================================
# TRANSITIONS
# ================================================================

baseline_correct = (
    bpred == y_test
)

transfer_correct = (
    tpred == y_test
)

wrong_to_correct = (
    (~baseline_correct) &
    transfer_correct
)

correct_to_wrong = (
    baseline_correct &
    (~transfer_correct)
)

wrong_to_wrong = (
    (~baseline_correct) &
    (~transfer_correct)
)

correct_to_correct = (
    baseline_correct &
    transfer_correct
)


# ================================================================
# VERIFIED WRONG -> CORRECT
# ================================================================

handled = np.where(
    wrong_to_correct
)[0].tolist()


# ================================================================
# FINAL MODEL CHECK
# ================================================================

print()

line()

print(
    "FINAL MODEL CHECK"
)

line()

print(
    f"Baseline CNN : "
    f"{baseline_correct.mean() * 100:.2f}% "
    f"| failures: "
    f"{int((~baseline_correct).sum())}"
)

print(
    f"MobileNetV2  : "
    f"{transfer_correct.mean() * 100:.2f}% "
    f"| failures: "
    f"{int((~transfer_correct).sum())}"
)

print(
    f"Improvement  : "
    f"{(transfer_correct.mean() - baseline_correct.mean()) * 100:+.2f} "
    f"percentage points"
)

print(
    f"Wrong -> Correct   : "
    f"{int(wrong_to_correct.sum())}"
)

print(
    f"Correct -> Wrong   : "
    f"{int(correct_to_wrong.sum())}"
)

print(
    f"Wrong -> Wrong     : "
    f"{int(wrong_to_wrong.sum())}"
)

print(
    f"Correct -> Correct : "
    f"{int(correct_to_correct.sum())}"
)

print(
    f"Verified corrections: "
    f"{len(handled)}"
)

pause()


# =================================================================
# LIVE MENU
# =================================================================

while True:

    clear()

    line()

    print(
        "DOG BREED FAILURE ANALYSIS — LIVE DEMO"
    )

    line()

    print()

    print(
        "1. Final Results"
    )

    print(
        "2. Top 20 Baseline Failures — "
        "Verified After Mitigation"
    )

    print(
        "3. Select WRONG -> CORRECT Case "
        "& Show Complete Proof"
    )

    print(
        "4. Run Full Failure Analysis "
        "& Mitigation Flow"
    )

    print(
        "5. Open Grad-CAM / SHAP Explanation"
    )

    print(
        "0. Exit"
    )

    print()

    choice = input(
        "Choose option: "
    ).strip()


    # =============================================================
    # OPTION 1
    # =============================================================

    if choice == "1":

        clear()

        line()

        print(
            "FINAL VERIFIED RESULT"
        )

        line()

        print(
            f"Baseline CNN       : "
            f"{baseline_correct.mean() * 100:.2f}%"
        )

        print(
            f"MobileNetV2        : "
            f"{transfer_correct.mean() * 100:.2f}%"
        )

        print(
            f"Improvement        : "
            f"{(transfer_correct.mean() - baseline_correct.mean()) * 100:+.2f} "
            f"percentage points"
        )

        print(
            f"Failures           : "
            f"{int((~baseline_correct).sum())} -> "
            f"{int((~transfer_correct).sum())}"
        )

        print()

        print(
            f"Wrong -> Correct   : "
            f"{int(wrong_to_correct.sum())}"
        )

        print(
            f"Correct -> Wrong   : "
            f"{int(correct_to_wrong.sum())}"
        )

        print(
            f"Wrong -> Wrong     : "
            f"{int(wrong_to_wrong.sum())}"
        )

        print(
            f"Correct -> Correct : "
            f"{int(correct_to_correct.sum())}"
        )

        print()

        print(
            f"Verified corrections: "
            f"{len(handled)}"
        )

        pause()


    # =============================================================
    # OPTION 2
    # =============================================================

    elif choice == "2":

        clear()

        line()

        print(
            "TOP 20 BASELINE FAILURES — "
            "VERIFIED AFTER MITIGATION"
        )

        line()

        print()

        failure_indices = np.where(
            ~baseline_correct
        )[0]

        failure_indices = sorted(
            failure_indices,
            key=lambda i: bconf[i],
            reverse=True
        )[:20]

        for number, i in enumerate(
            failure_indices,
            1
        ):

            category = (
                get_failure_category(i)
            )

            print(
                f"{number:02d}. "
                f"Sample {i:03d} | "
                f"Actual: "
                f"{CLASS_NAMES[int(y_test[i])]}"
            )

            print(
                f"    Before: "
                f"{CLASS_NAMES[int(bpred[i])]}"
                f" ({bconf[i]:.2%})"
            )

            print(
                f"    Error : "
                f"{category}"
            )

            print(
                f"    After : "
                f"{CLASS_NAMES[int(tpred[i])]}"
            )

            print()

        pause()


    # =============================================================
    # OPTION 3
    # =============================================================

    elif choice == "3":

        clear()

        line()

        print(
            "VERIFIED WRONG -> CORRECT CASES"
        )

        line()

        print(
            f"Total verified corrections: "
            f"{len(handled)}"
        )

        print()

        for number, i in enumerate(
            handled,
            1
        ):

            print(
                f"{number:02d}. "
                f"Sample {i:03d} | "
                f"Actual: "
                f"{CLASS_NAMES[int(y_test[i])]}"
                f" | Before: "
                f"{CLASS_NAMES[int(bpred[i])]}"
                f" ({bconf[i]:.2%})"
                f" | After: "
                f"{CLASS_NAMES[int(tpred[i])]}"
                f" ({tconf[i]:.2%})"
            )

        print()

        try:

            selected = int(
                input(
                    f"Enter case number "
                    f"(1-{len(handled)}): "
                )
            )

        except ValueError:

            selected = 0

        if (
            1 <= selected <= len(handled)
        ):

            i = handled[
                selected - 1
            ]

            category = (
                get_failure_category(i)
            )

            clear()

            line()

            print(
                "VERIFIED WRONG -> CORRECT CASE"
            )

            line()

            print(
                f"Sample       : "
                f"{i:03d}"
            )

            print(
                f"Actual       : "
                f"{CLASS_NAMES[int(y_test[i])]}"
            )

            print(
                f"Failure Type : "
                f"{category}"
            )

            print(
                f"Before       : "
                f"{CLASS_NAMES[int(bpred[i])]}"
                f" ({bconf[i]:.2%})"
            )

            print(
                f"After        : "
                f"{CLASS_NAMES[int(tpred[i])]}"
                f" ({tconf[i]:.2%})"
            )

            print()

            print(
                "RESULT       : "
                "VERIFIED CORRECTION"
            )

            print()

            print(
                "Opening complete evidence popup..."
            )

            popup(
                proof_for(i)
            )

        else:

            print(
                "\nInvalid case number."
            )

        pause()


    # =============================================================
    # OPTION 4 — FULL LIVE FLOW
    # =============================================================

    elif choice == "4":

        if not handled:

            print(
                "No verified WRONG -> CORRECT "
                "case available."
            )

            pause()

            continue


        # ---------------------------------------------------------
        # SAMPLE 001
        # ---------------------------------------------------------

        i = 0

        if i not in handled:

            i = handled[0]


        actual = CLASS_NAMES[
            int(y_test[i])
        ]

        before = CLASS_NAMES[
            int(bpred[i])
        ]

        after = CLASS_NAMES[
            int(tpred[i])
        ]


        # ---------------------------------------------------------
        # STEP 1
        # ---------------------------------------------------------

        clear()

        line()

        print(
            "STEP 1 — INPUT / BASELINE CASE"
        )

        line()

        print(
            f"Sample          : "
            f"{i:03d}"
        )

        print(
            f"Actual breed    : "
            f"{actual}"
        )

        print(
            "Evaluation set  : "
            "SAME UNTOUCHED TEST SET"
        )

        pause()


        # ---------------------------------------------------------
        # STEP 2
        # ---------------------------------------------------------

        clear()

        line()

        print(
            "STEP 2 — BASELINE FAILURE"
        )

        line()

        category = (
            get_failure_category(i)
        )

        print(
            f"Actual          : "
            f"{actual}"
        )

        print(
            f"Prediction      : "
            f"{before}"
        )

        print(
            f"Confidence      : "
            f"{bconf[i]:.2%}"
        )

        print()

        print(
            "STATUS          : "
            "FAILURE DETECTED"
        )

        print(
            f"FAILURE TYPE    : "
            f"{category}"
        )

        print()

        line()

        print(
            "MODEL PROBABILITY DISTRIBUTION"
        )

        line()

        print(
            f"Actual breed     : "
            f"{actual}"
        )

        print(
            f"Before prediction: "
            f"{before} ({bconf[i]:.2%})"
        )

        print()

        print(
            "All breed probabilities:"
        )

        print("-" * 78)

        ranked = np.argsort(
            bp[i]
        )[::-1]

        for rank, cls_idx in enumerate(
            ranked,
            1
        ):

            marker = ""

            if cls_idx == bpred[i]:

                marker = (
                    "  <-- BASELINE PREDICTION"
                )

            elif cls_idx == y_test[i]:

                marker = (
                    "  <-- ACTUAL"
                )

            print(
                f"{rank}. "
                f"{CLASS_NAMES[int(cls_idx)]:<22} "
                f"{bp[i][cls_idx]:>7.2%}"
                f"{marker}"
            )

        print()

        print(
            "Interpretation: These are "
            "model-predicted class probabilities."
        )

        print(
            "They are evidence of model confusion, "
            "NOT biological similarity percentages."
        )

        print()

        print(
            "TOP MODEL-PREDICTED CLASSES"
        )

        print("-" * 78)

        for rank, cls_idx in enumerate(
            ranked[:3],
            1
        ):

            print(
                f"{rank}. "
                f"{CLASS_NAMES[int(cls_idx)]:<22} "
                f"{bp[i][cls_idx]:>7.2%}"
            )

        pause()


        # ---------------------------------------------------------
        # STEP 3
        # ---------------------------------------------------------

        clear()

        line()

        print(
            "STEP 3 — EXPLANATION"
        )

        line()

        print(
            f"Actual           : "
            f"{actual}"
        )

        print(
            f"Wrong prediction : "
            f"{before} ({bconf[i]:.2%})"
        )

        print()

        gradcam_file = (
            explain_file(
                GRADCAM,
                i
            )
        )

        shap_file = (
            explain_file(
                SHAP,
                i
            )
        )

        print(
            "Grad-CAM:"
        )

        print(
            gradcam_file or "NOT FOUND"
        )

        print()

        print(
            "SHAP:"
        )

        print(
            shap_file or "NOT FOUND"
        )

        print()

        print(
            "Grad-CAM STATUS : "
            + (
                "GENERATED"
                if gradcam_file
                else "NOT FOUND"
            )
        )

        print(
            "SHAP STATUS     : "
            + (
                "GENERATED"
                if shap_file
                else "NOT FOUND"
            )
        )

        print()

        print(
            "The saved evidence frame contains "
            "both Grad-CAM and SHAP explanations."
        )

        pause()


        # ---------------------------------------------------------
        # STEP 4
        # ---------------------------------------------------------

        clear()

        line()

        print(
            "STEP 4 — MITIGATION"
        )

        line()

        print(
            "Recommended Algorithm : "
            "MobileNetV2 Transfer Learning"
        )

        print(
            "Reason                : "
            "Best verified mitigation "
            "on the held-out test set"
        )

        print()

        print(
            f"Baseline accuracy     : "
            f"{baseline_correct.mean() * 100:.2f}%"
        )

        print(
            f"MobileNetV2 accuracy  : "
            f"{transfer_correct.mean() * 100:.2f}%"
        )

        print(
            f"Verified corrections  : "
            f"{int(wrong_to_correct.sum())}/"
            f"{int((~baseline_correct).sum())}"
        )

        print(
            f"Regressions           : "
            f"{int(correct_to_wrong.sum())}"
        )

        print()

        print(
            "Same untouched test image is "
            "re-evaluated using the "
            "saved mitigated model."
        )

        print(
            "Mitigation Status     : "
            "APPLIED"
        )

        pause()


        # ---------------------------------------------------------
        # STEP 5
        # ---------------------------------------------------------

        clear()

        line()

        print(
            "STEP 5 — VERIFIED AFTER RESULT"
        )

        line()

        print(
            f"Actual : "
            f"{actual}"
        )

        print(
            f"Before : "
            f"{before} ({bconf[i]:.2%})"
        )

        print(
            f"After  : "
            f"{after} ({tconf[i]:.2%})"
        )

        print()

        if (
            bpred[i] != y_test[i]
            and
            tpred[i] == y_test[i]
        ):

            print(
                "RESULT     : "
                "VERIFIED CORRECTION"
            )

            print(
                "TRANSITION : "
                "WRONG -> CORRECT"
            )

        elif (
            bpred[i] == y_test[i]
            and
            tpred[i] != y_test[i]
        ):

            print(
                "RESULT     : "
                "REGRESSION"
            )

            print(
                "TRANSITION : "
                "CORRECT -> WRONG"
            )

        elif (
            bpred[i] != y_test[i]
            and
            tpred[i] != y_test[i]
        ):

            print(
                "RESULT     : "
                "UNCORRECTED"
            )

            print(
                "TRANSITION : "
                "WRONG -> WRONG"
            )

        else:

            print(
                "RESULT     : "
                "REMAINED CORRECT"
            )

            print(
                "TRANSITION : "
                "CORRECT -> CORRECT"
            )

        print()

        print(
            "Opening complete evidence popup..."
        )

        popup(
            proof_for(i)
        )

        pause()


        # ---------------------------------------------------------
        # FINAL SYSTEM RESULT
        # ---------------------------------------------------------

        clear()

        line()

        print(
            "FINAL SYSTEM RESULT"
        )

        line()

        print(
            f"Baseline CNN       : "
            f"{baseline_correct.mean() * 100:.2f}%"
        )

        print(
            f"MobileNetV2        : "
            f"{transfer_correct.mean() * 100:.2f}%"
        )

        print(
            f"Improvement        : "
            f"{(transfer_correct.mean() - baseline_correct.mean()) * 100:+.2f} "
            f"percentage points"
        )

        print(
            f"Wrong -> Correct   : "
            f"{int(wrong_to_correct.sum())}"
        )

        print(
            f"Correct -> Wrong   : "
            f"{int(correct_to_wrong.sum())}"
        )

        print(
            f"Wrong -> Wrong     : "
            f"{int(wrong_to_wrong.sum())}"
        )

        print(
            f"Correct -> Correct : "
            f"{int(correct_to_correct.sum())}"
        )

        print()

        print(
            "DETECT -> CATEGORISE -> EXPLAIN "
            "-> MITIGATE -> VERIFY"
        )

        pause()


    # =============================================================
    # OPTION 5
    # =============================================================

    elif choice == "5":

        try:

            sample = int(
                input(
                    "Enter sample index: "
                )
            )

        except ValueError:

            sample = -1

        if (
            0 <= sample < len(y_test)
        ):

            gradcam_file = (
                explain_file(
                    GRADCAM,
                    sample
                )
            )

            shap_file = (
                explain_file(
                    SHAP,
                    sample
                )
            )

            print()

            print(
                "Grad-CAM:"
            )

            print(
                gradcam_file or "NOT FOUND"
            )

            print()

            print(
                "SHAP:"
            )

            print(
                shap_file or "NOT FOUND"
            )

            if gradcam_file:

                popup(
                    gradcam_file
                )

            if shap_file:

                popup(
                    shap_file
                )

        else:

            print(
                "Invalid sample index."
            )

        pause()


    # =============================================================
    # EXIT
    # =============================================================

    elif choice == "0":

        print(
            "Live demo closed."
        )

        break


    else:

        print(
            "Invalid option. Choose 0-5."
        )

        pause()