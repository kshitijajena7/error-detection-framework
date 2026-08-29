import os
import shutil
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from dog_breed_data_loader import load_data, CLASS_NAMES

# ============================================================
# 48 VERIFIED HANDLED VIVA PROOFS
#
# IMPORTANT VISUAL CHANGE:
# BEFORE now shows:
#   LEFT  = actual test image
#   RIGHT = real reference image of the WRONG predicted breed
#
# AFTER shows the SAME actual test image with the corrected
# MobileNetV2 prediction.
#
# Existing Grad-CAM and SHAP files are reused when available.
# No prediction is manually assigned.
# ============================================================

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

BASELINE_MODEL = os.path.join(
    ROOT, "models", "dog_breed_cnn.h5"
)

TRANSFER_MODEL = os.path.join(
    ROOT, "models", "dog_breed_cnn_transfer.h5"
)

GRADCAM_DIR = os.path.join(
    ROOT, "results", "dog_breed_gradcam"
)

SHAP_DIR = os.path.join(
    ROOT, "results", "dog_breed_shap"
)

OUTPUT_DIR = os.path.join(
    ROOT, "results", "dog_breed", "viva_handled_48"
)

# Clean ONLY the previous generated handled-proof folder.
# Do not touch Grad-CAM, SHAP, models, datasets, or CSVs.
if os.path.exists(OUTPUT_DIR):
    shutil.rmtree(OUTPUT_DIR)

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 78)
print("DOG BREED — 48 HANDLED VIVA PROOF GENERATOR")
print("=" * 78)
print("BEFORE = actual image + REAL wrong-predicted-breed reference")
print("AFTER  = same test image + REAL corrected prediction")
print()

# ============================================================
# LOAD DATA
# ============================================================

print("[INFO] Loading dog-breed dataset...")

(
    x_train,
    y_train,
    x_val,
    y_val,
    x_test,
    y_test
) = load_data()

print("Train:", x_train.shape)
print("Validation:", x_val.shape)
print("Test:", x_test.shape)
print("Classes:", CLASS_NAMES)

# ============================================================
# LOAD SAVED MODELS
# ============================================================

print()
print("[INFO] Loading baseline CNN...")
baseline_model = tf.keras.models.load_model(
    BASELINE_MODEL,
    compile=False
)

print("[INFO] Loading MobileNetV2 transfer model...")
transfer_model = tf.keras.models.load_model(
    TRANSFER_MODEL,
    compile=False
)

# ============================================================
# REAL PREDICTIONS
# ============================================================

print()
print("[INFO] Generating predictions from saved models...")

baseline_probs = baseline_model.predict(
    x_test,
    batch_size=16,
    verbose=0
)

transfer_probs = transfer_model.predict(
    x_test,
    batch_size=16,
    verbose=0
)

baseline_pred = np.argmax(
    baseline_probs,
    axis=1
)

transfer_pred = np.argmax(
    transfer_probs,
    axis=1
)

baseline_conf = np.max(
    baseline_probs,
    axis=1
)

transfer_conf = np.max(
    transfer_probs,
    axis=1
)

# ============================================================
# VERIFY WRONG -> CORRECT CASES
# ============================================================

handled_indices = [
    i
    for i in range(len(y_test))
    if (
        baseline_pred[i] != int(y_test[i])
        and
        transfer_pred[i] == int(y_test[i])
    )
]

print()
print("=" * 78)
print("REAL PREDICTION CHANGE CHECK")
print("=" * 78)

print(
    "WRONG -> CORRECT :",
    len(handled_indices)
)

print(
    "CORRECT -> WRONG :",
    sum(
        baseline_pred[i] == int(y_test[i])
        and transfer_pred[i] != int(y_test[i])
        for i in range(len(y_test))
    )
)

print(
    "WRONG -> WRONG   :",
    sum(
        baseline_pred[i] != int(y_test[i])
        and transfer_pred[i] != int(y_test[i])
        for i in range(len(y_test))
    )
)

print(
    "CORRECT -> CORRECT:",
    sum(
        baseline_pred[i] == int(y_test[i])
        and transfer_pred[i] == int(y_test[i])
        for i in range(len(y_test))
    )
)

if len(handled_indices) != 48:
    print()
    print(
        "[WARNING] Saved models currently verify",
        len(handled_indices),
        "WRONG -> CORRECT cases."
    )
    print("No additional cases will be invented.")

# ============================================================
# FIND EXISTING EXPLANATION FILES
# ============================================================

def find_existing_image(
    directory,
    sample_index,
    preferred_terms=()
):
    """
    Find an existing explanation image containing the exact
    zero-padded sample number.
    """
    if not os.path.isdir(directory):
        return None

    padded = str(sample_index).zfill(3)
    candidates = []

    for root, _, files in os.walk(directory):
        for filename in files:

            if not filename.lower().endswith(
                (".png", ".jpg", ".jpeg", ".webp")
            ):
                continue

            lower = filename.lower()

            if padded not in lower:
                continue

            candidates.append(
                os.path.join(root, filename)
            )

    for candidate in candidates:

        lower = os.path.basename(
            candidate
        ).lower()

        if all(
            term.lower() in lower
            for term in preferred_terms
        ):
            return candidate

    return (
        candidates[0]
        if candidates
        else None
    )


def read_image(path):

    if not path:
        return None

    try:
        return plt.imread(path)

    except Exception:
        return None


# ============================================================
# FIND REAL REFERENCE IMAGE FOR WRONG PREDICTION
# ============================================================

def find_wrong_breed_reference(
    wrong_class_index,
    sample_index
):
    """
    Select a REAL training image belonging to the breed that
    the baseline model wrongly predicted.

    We intentionally use the training set so the reference
    image is not the same test image.
    """

    matches = np.where(
        y_train.astype(int)
        ==
        int(wrong_class_index)
    )[0]

    if len(matches) == 0:
        return None, None

    # Deterministic choice based on sample index.
    # This keeps the same reference every time the script runs.
    position = int(sample_index) % len(matches)

    train_index = int(
        matches[position]
    )

    return (
        x_train[train_index],
        train_index
    )


# ============================================================
# MAKE ONE VIVA FRAME
# ============================================================

def make_frame(
    case_number,
    sample_index
):

    actual_index = int(
        y_test[sample_index]
    )

    before_index = int(
        baseline_pred[sample_index]
    )

    after_index = int(
        transfer_pred[sample_index]
    )

    actual_name = CLASS_NAMES[
        actual_index
    ]

    before_name = CLASS_NAMES[
        before_index
    ]

    after_name = CLASS_NAMES[
        after_index
    ]

    before_conf = float(
        baseline_conf[sample_index]
    )

    after_conf = float(
        transfer_conf[sample_index]
    )

    # --------------------------------------------------------
    # Existing Grad-CAM / SHAP
    # --------------------------------------------------------

    gradcam_path = find_existing_image(
        GRADCAM_DIR,
        sample_index,
        ("test",)
    )

    shap_path = find_existing_image(
        SHAP_DIR,
        sample_index,
        ("sample",)
    )

    gradcam_image = read_image(
        gradcam_path
    )

    shap_image = read_image(
        shap_path
    )

    # --------------------------------------------------------
    # Actual test image
    # --------------------------------------------------------

    actual_image = np.asarray(
        x_test[sample_index]
    )

    # --------------------------------------------------------
    # REAL WRONG PREDICTION REFERENCE IMAGE
    # --------------------------------------------------------

    wrong_reference, reference_train_index = (
        find_wrong_breed_reference(
            before_index,
            sample_index
        )
    )

    # --------------------------------------------------------
    # FIGURE
    # --------------------------------------------------------

    fig = plt.figure(
        figsize=(20, 14)
    )

    gs = fig.add_gridspec(
        5,
        4,
        height_ratios=[
            2.7,
            2.7,
            2.0,
            1.7,
            1.0
        ],
        hspace=0.55,
        wspace=0.25
    )

    # ========================================================
    # 1 ORIGINAL IMAGE
    # ========================================================

    ax = fig.add_subplot(
        gs[0, 0]
    )

    ax.imshow(
        np.clip(
            actual_image,
            0,
            1
        )
    )

    ax.set_title(
        "1. ORIGINAL TEST IMAGE",
        fontsize=13,
        fontweight="bold"
    )

    ax.axis("off")

    # ========================================================
    # 2 BEFORE — ACTUAL + WRONG REFERENCE
    # ========================================================

    before_sub = gs[0, 1].subgridspec(
        1,
        2,
        wspace=0.08
    )

    ax_actual = fig.add_subplot(
        before_sub[0, 0]
    )

    ax_actual.imshow(
        np.clip(
            actual_image,
            0,
            1
        )
    )

    ax_actual.set_title(
        "ACTUAL",
        fontsize=10,
        fontweight="bold"
    )

    ax_actual.axis("off")

    ax_wrong = fig.add_subplot(
        before_sub[0, 1]
    )

    if wrong_reference is not None:

        ax_wrong.imshow(
            np.clip(
                wrong_reference,
                0,
                1
            )
        )

        ax_wrong.set_title(
            "WRONG\nREFERENCE",
            fontsize=9,
            fontweight="bold"
        )

    else:

        ax_wrong.text(
            0.5,
            0.5,
            "REFERENCE\nNOT FOUND",
            ha="center",
            va="center"
        )

    ax_wrong.axis("off")

    ax_before_label = fig.add_subplot(
        gs[0, 1]
    )

    ax_before_label.patch.set_alpha(
        0
    )

    ax_before_label.text(
        0.5,
        -0.18,
        (
            f"Actual: {actual_name}\n"
            f"Baseline predicted: "
            f"{before_name} ❌\n"
            f"Confidence: {before_conf:.2%}\n"
            f"Reference: real training image"
        ),
        transform=ax_before_label.transAxes,
        ha="center",
        va="top",
        fontsize=9
    )

    ax_before_label.axis("off")

    # ========================================================
    # 3 GRAD-CAM
    # ========================================================

    ax = fig.add_subplot(
        gs[0, 2]
    )

    if gradcam_image is not None:

        ax.imshow(
            gradcam_image
        )

        title = (
            "3. EXISTING GRAD-CAM"
        )

    else:

        ax.text(
            0.5,
            0.5,
            "GRAD-CAM\n"
            "NOT AVAILABLE\n"
            "FOR THIS SAVED RUN",
            ha="center",
            va="center",
            fontsize=11
        )

        title = (
            "3. GRAD-CAM — NOT AVAILABLE"
        )

    ax.set_title(
        title,
        fontsize=13,
        fontweight="bold"
    )

    ax.axis("off")

    # ========================================================
    # 4 SHAP
    # ========================================================

    ax = fig.add_subplot(
        gs[0, 3]
    )

    if shap_image is not None:

        ax.imshow(
            shap_image
        )

        title = (
            "4. EXISTING SHAP"
        )

    else:

        ax.text(
            0.5,
            0.5,
            "SHAP\n"
            "NOT AVAILABLE\n"
            "FOR THIS SAVED RUN",
            ha="center",
            va="center",
            fontsize=11
        )

        title = (
            "4. SHAP — NOT AVAILABLE"
        )

    ax.set_title(
        title,
        fontsize=13,
        fontweight="bold"
    )

    ax.axis("off")

    # ========================================================
    # 5 ERROR DETAILS
    # ========================================================

    ax = fig.add_subplot(
        gs[1, 0:2]
    )

    ax.axis("off")

    details = (
        "5. ERROR IDENTIFICATION\n\n"
        f"Sample index       : {sample_index}\n"
        f"Actual breed       : {actual_name}\n"
        f"Wrong prediction   : {before_name}\n"
        f"Before confidence  : {before_conf:.2%}\n\n"
        "The baseline model selected a different breed.\n"
        "The reference image above shows the breed\n"
        "that the baseline model incorrectly selected."
    )

    ax.text(
        0.02,
        0.95,
        details,
        transform=ax.transAxes,
        va="top",
        fontsize=11
    )

    # ========================================================
    # 6 MITIGATION
    # ========================================================

    ax = fig.add_subplot(
        gs[1, 2:4]
    )

    ax.axis("off")

    mitigation = (
        "6. MITIGATION ALGORITHM\n\n"
        "MobileNetV2 Transfer Learning\n\n"
        "• ImageNet pretrained features\n"
        "• Classification-head training\n"
        "• Fine-tuning of later layers\n"
        "• SAME untouched test image re-evaluated\n"
        "• Result verified against the true label"
    )

    ax.text(
        0.02,
        0.95,
        mitigation,
        transform=ax.transAxes,
        va="top",
        fontsize=11
    )

    # ========================================================
    # 7 REAL BEFORE -> AFTER COMPARISON
    # ========================================================

    ax = fig.add_subplot(
        gs[2, :]
    )

    ax.axis("off")

    comparison = (
        "7. REAL BEFORE → AFTER COMPARISON\n\n"
        f"BEFORE: {before_name} ❌ "
        f"({before_conf:.2%})"
        "          →          "
        f"AFTER: {after_name} ✅ "
        f"({after_conf:.2%})\n\n"
        f"ACTUAL: {actual_name}\n\n"
        "SAME TEST IMAGE • REAL SAVED MODEL PREDICTIONS"
    )

    ax.text(
        0.5,
        0.5,
        comparison,
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=16,
        fontweight="bold"
    )

    # ========================================================
    # 8 AFTER IMAGE + CORRECT RESULT
    # ========================================================

    after_sub = gs[3, 1:3].subgridspec(
        1,
        2,
        wspace=0.15
    )

    ax1 = fig.add_subplot(
        after_sub[0, 0]
    )

    ax1.imshow(
        np.clip(
            actual_image,
            0,
            1
        )
    )

    ax1.set_title(
        "AFTER — SAME IMAGE",
        fontsize=11,
        fontweight="bold"
    )

    ax1.axis("off")

    ax2 = fig.add_subplot(
        after_sub[0, 1]
    )

    ax2.axis("off")

    ax2.text(
        0.5,
        0.55,
        (
            "CORRECT PREDICTION ✓\n\n"
            f"{after_name}\n"
            f"{after_conf:.2%}\n\n"
            f"Actual: {actual_name}"
        ),
        ha="center",
        va="center",
        fontsize=13,
        fontweight="bold"
    )

    # ========================================================
    # 9 FINAL STATUS
    # ========================================================

    ax = fig.add_subplot(
        gs[4, :]
    )

    ax.axis("off")

    ax.text(
        0.5,
        0.5,
        "✓ WRONG → CORRECT  |  MITIGATION HANDLED",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=20,
        fontweight="bold"
    )

    # ========================================================
    # TITLE
    # ========================================================

    fig.suptitle(
        (
            f"MODEL FAILURE MITIGATION — CASE "
            f"{case_number:02d} | SAMPLE "
            f"{sample_index:03d}"
        ),
        fontsize=21,
        fontweight="bold"
    )

    # ========================================================
    # SAVE
    # ========================================================

    output_path = os.path.join(
        OUTPUT_DIR,
        (
            f"handled_{case_number:02d}"
            f"_sample_{sample_index:03d}.png"
        )
    )

    plt.savefig(
        output_path,
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(
        fig
    )

    return (
        output_path,
        gradcam_path,
        shap_path,
        reference_train_index
    )


# ============================================================
# GENERATE ALL VERIFIED HANDLED CASES
# ============================================================

print()
print("=" * 78)
print("GENERATING HANDLED CASE PROOFS")
print("=" * 78)

records = []

for case_number, sample_index in enumerate(
    handled_indices,
    start=1
):

    print(
        f"[{case_number:02d}/{len(handled_indices):02d}] "
        f"Sample {sample_index:03d} | "
        f"{CLASS_NAMES[int(baseline_pred[sample_index])]} "
        f"→ "
        f"{CLASS_NAMES[int(transfer_pred[sample_index])]}"
    )

    (
        proof_path,
        gradcam_path,
        shap_path,
        reference_train_index
    ) = make_frame(
        case_number,
        sample_index
    )

    records.append({
        "case": case_number,
        "sample_index": sample_index,
        "actual": CLASS_NAMES[
            int(y_test[sample_index])
        ],
        "before_prediction": CLASS_NAMES[
            int(baseline_pred[sample_index])
        ],
        "before_confidence": float(
            baseline_conf[sample_index]
        ),
        "after_prediction": CLASS_NAMES[
            int(transfer_pred[sample_index])
        ],
        "after_confidence": float(
            transfer_conf[sample_index]
        ),
        "wrong_prediction_reference_train_index":
            reference_train_index,
        "status":
            "WRONG -> CORRECT",
        "gradcam_file":
            gradcam_path,
        "shap_file":
            shap_path,
        "proof_file":
            proof_path
    })


# ============================================================
# SAVE CSV
# ============================================================

csv_path = os.path.join(
    OUTPUT_DIR,
    "verified_handled_cases.csv"
)

pd.DataFrame(
    records
).to_csv(
    csv_path,
    index=False
)

print()
print("=" * 78)
print("VIVA HANDLED PROOF GENERATION COMPLETED")
print("=" * 78)

print(
    "Verified handled cases:",
    len(records)
)

print(
    "Output folder:",
    OUTPUT_DIR
)

print(
    "CSV:",
    csv_path
)

print()
print(
    "Each frame contains:"
)

print(
    "1. Original test image"
)

print(
    "2. Actual image + REAL wrong-predicted-breed reference"
)

print(
    "3. Existing Grad-CAM"
)

print(
    "4. Existing SHAP"
)

print(
    "5. Error identification"
)

print(
    "6. MobileNetV2 mitigation"
)

print(
    "7. Real before -> after comparison"
)

print(
    "8. Same image after mitigation + correct result"
)

print(
    "9. HANDLED status"
)

print()
print(
    "No prediction was manually assigned."
)

print(
    "No new Grad-CAM or SHAP was fabricated."
)

print("=" * 78)