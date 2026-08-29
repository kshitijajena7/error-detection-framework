import os
import re
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from dog_breed_data_loader import load_data, CLASS_NAMES


# ============================================================
# PROJECT PATHS
# ============================================================

ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

BASELINE_MODEL_PATH = os.path.join(
    ROOT,
    "models",
    "dog_breed_cnn.h5"
)

TRANSFER_MODEL_PATH = os.path.join(
    ROOT,
    "models",
    "dog_breed_cnn_transfer.h5"
)

GRADCAM_DIR = os.path.join(
    ROOT,
    "results",
    "dog_breed_gradcam"
)

SHAP_DIR = os.path.join(
    ROOT,
    "results",
    "dog_breed_shap"
)

COMPARISON_DIR = os.path.join(
    ROOT,
    "results",
    "dog_failure_comparison"
)

OUTPUT_DIR = os.path.join(
    ROOT,
    "results",
    "dog_breed",
    "viva_proofs"
)

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)

CSV_PATH = os.path.join(
    OUTPUT_DIR,
    "viva_top10_real_results.csv"
)


# ============================================================
# HEADER
# ============================================================

print("=" * 75)
print("DOG BREED — VIVA PROOF ASSEMBLER")
print("=" * 75)

print()
print("IMPORTANT:")
print("Existing Grad-CAM and SHAP images will be USED.")
print("They will NOT be regenerated.")
print("Predictions are calculated from the saved models.")
print()


# ============================================================
# CHECK DIRECTORIES
# ============================================================

for path, name in [
    (GRADCAM_DIR, "Grad-CAM"),
    (SHAP_DIR, "SHAP"),
]:

    if not os.path.exists(path):

        raise FileNotFoundError(
            f"{name} directory not found:\n{path}"
        )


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

print()
print("Train      :", x_train.shape)
print("Validation :", x_val.shape)
print("Test       :", x_test.shape)
print("Classes    :", CLASS_NAMES)


# ============================================================
# LOAD MODELS
# ============================================================

if not os.path.exists(BASELINE_MODEL_PATH):

    raise FileNotFoundError(
        "Baseline model not found:\n"
        + BASELINE_MODEL_PATH
    )

if not os.path.exists(TRANSFER_MODEL_PATH):

    raise FileNotFoundError(
        "MobileNetV2 transfer model not found:\n"
        + TRANSFER_MODEL_PATH
    )


print()
print("[INFO] Loading baseline CNN...")

baseline_model = tf.keras.models.load_model(
    BASELINE_MODEL_PATH,
    compile=False
)

print(
    "[INFO] Loading MobileNetV2 transfer model..."
)

transfer_model = tf.keras.models.load_model(
    TRANSFER_MODEL_PATH,
    compile=False
)


# ============================================================
# REAL PREDICTIONS
# ============================================================

print()
print("[INFO] Calculating real predictions...")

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


baseline_predictions = np.argmax(
    baseline_probs,
    axis=1
)

transfer_predictions = np.argmax(
    transfer_probs,
    axis=1
)

baseline_confidence = np.max(
    baseline_probs,
    axis=1
)

transfer_confidence = np.max(
    transfer_probs,
    axis=1
)


# ============================================================
# TOP 10 FINAL MOBILE-NET FAILURES
# ============================================================

failure_indices = np.where(
    transfer_predictions != y_test
)[0]

print()
print("=" * 75)
print("CURRENT MOBILE-NETV2 FAILURES")
print("=" * 75)

print(
    "Total failures:",
    len(failure_indices)
)


# Highest confidence failures first.
top10_indices = sorted(
    failure_indices,
    key=lambda i: transfer_confidence[i],
    reverse=True
)[:10]


print()
print("TOP 10 REAL FAILURES")
print("-" * 75)

for rank, index in enumerate(
    top10_indices,
    start=1
):

    print(
        f"{rank:02d}. "
        f"Sample {index:03d} | "
        f"Actual: {CLASS_NAMES[y_test[index]]} | "
        f"Prediction: "
        f"{CLASS_NAMES[transfer_predictions[index]]} | "
        f"Confidence: "
        f"{transfer_confidence[index]:.2%}"
    )


# ============================================================
# FIND EXISTING IMAGE BY SAMPLE INDEX
# ============================================================

def find_sample_file(
    directory,
    sample_index,
    preferred_words=None
):

    if preferred_words is None:
        preferred_words = []

    if not os.path.exists(directory):
        return None

    files = []

    for root, _, filenames in os.walk(directory):

        for filename in filenames:

            if not filename.lower().endswith(
                (".png", ".jpg", ".jpeg", ".webp")
            ):
                continue

            full_path = os.path.join(
                root,
                filename
            )

            files.append(
                full_path
            )

    # --------------------------------------------------------
    # Search exact zero-padded sample number.
    # Example:
    # sample_045
    # test_045
    # --------------------------------------------------------

    padded = str(
        sample_index
    ).zfill(3)

    exact_matches = []

    for path in files:

        name = os.path.basename(
            path
        ).lower()

        if re.search(
            rf"(sample|test)[_\-]?{padded}(?:\D|$)",
            name
        ):

            exact_matches.append(
                path
            )

    if exact_matches:

        # Prefer requested keywords.
        for path in exact_matches:

            name = os.path.basename(
                path
            ).lower()

            if all(
                word.lower() in name
                for word in preferred_words
            ):

                return path

        return exact_matches[0]

    # --------------------------------------------------------
    # Fallback: sample number anywhere in filename.
    # --------------------------------------------------------

    for path in files:

        name = os.path.basename(
            path
        ).lower()

        if padded in name:

            return path

    return None


# ============================================================
# IMAGE READER
# ============================================================

def read_image(path):

    if path is None:
        return None

    try:

        image = plt.imread(
            path
        )

        return image

    except Exception as error:

        print(
            "[WARNING] Could not read:",
            path
        )

        print(
            "Reason:",
            error
        )

        return None


# ============================================================
# ERROR CATEGORY
# ============================================================

def error_category(
    actual,
    predicted,
    confidence
):

    similar_pairs = {

        frozenset([
            "Alaskan_Malamute",
            "Siberian_Husky"
        ]),

        frozenset([
            "Golden_Retriever",
            "Labrador_Retriever"
        ]),

        frozenset([
            "Golden_Retriever",
            "German_Shepherd"
        ]),

        frozenset([
            "German_Shepherd",
            "Siberian_Husky"
        ]),

        frozenset([
            "Doberman",
            "German_Shepherd"
        ])
    }

    if frozenset([
        actual,
        predicted
    ]) in similar_pairs:

        if confidence >= 0.80:

            return (
                "Similar Breed + "
                "High Confidence"
            )

        return "Similar Breed"

    if confidence >= 0.80:

        return (
            "High Confidence "
            "Wrong Prediction"
        )

    return "Other Classification Error"


# ============================================================
# PREDICTION CHANGE
# ============================================================

def prediction_change(
    actual_index,
    before_index,
    after_index
):

    before_correct = (
        before_index == actual_index
    )

    after_correct = (
        after_index == actual_index
    )

    if (
        not before_correct
        and after_correct
    ):

        return "WRONG → CORRECT"

    if (
        before_correct
        and not after_correct
    ):

        return "CORRECT → WRONG"

    if (
        not before_correct
        and not after_correct
    ):

        return "WRONG → WRONG"

    return "CORRECT → CORRECT"


# ============================================================
# CREATE ONE COMPLETE VIVA FRAME
# ============================================================

def create_viva_frame(
    rank,
    sample_index
):

    actual_index = int(
        y_test[sample_index]
    )

    before_index = int(
        baseline_predictions[sample_index]
    )

    after_index = int(
        transfer_predictions[sample_index]
    )

    actual = CLASS_NAMES[
        actual_index
    ]

    before = CLASS_NAMES[
        before_index
    ]

    after = CLASS_NAMES[
        after_index
    ]

    before_conf = float(
        baseline_confidence[sample_index]
    )

    after_conf = float(
        transfer_confidence[sample_index]
    )

    change = prediction_change(
        actual_index,
        before_index,
        after_index
    )

    category = error_category(
        actual,
        after,
        after_conf
    )

    if after_index == actual_index:

        status = "HANDLED"

    else:

        status = "STILL WRONG"


    # ========================================================
    # FIND EXISTING CURRENT GRAD-CAM
    # ========================================================

    gradcam_path = find_sample_file(
        GRADCAM_DIR,
        sample_index,
        ["test"]
    )


    # ========================================================
    # FIND EXISTING CURRENT SHAP
    # ========================================================

    shap_path = find_sample_file(
        SHAP_DIR,
        sample_index,
        ["sample"]
    )


    # ========================================================
    # FIND EXISTING COMPARISON IF AVAILABLE
    # ========================================================

    comparison_path = find_sample_file(
        COMPARISON_DIR,
        sample_index,
        []
    )


    print()
    print("-" * 75)
    print(
        f"CASE {rank} | SAMPLE {sample_index}"
    )
    print("-" * 75)

    print(
        "Actual:",
        actual
    )

    print(
        "Before:",
        before,
        f"({before_conf:.2%})"
    )

    print(
        "After:",
        after,
        f"({after_conf:.2%})"
    )

    print(
        "Change:",
        change
    )

    print(
        "Status:",
        status
    )

    print()
    print(
        "Existing Grad-CAM:",
        gradcam_path
    )

    print(
        "Existing SHAP:",
        shap_path
    )

    if comparison_path:

        print(
            "Existing comparison:",
            comparison_path
        )

    else:

        print(
            "Existing comparison: "
            "not available for this sample"
        )


    # ========================================================
    # ORIGINAL IMAGE
    # ========================================================

    original = x_test[
        sample_index
    ]


    # ========================================================
    # READ EXISTING EXPLANATIONS
    # ========================================================

    gradcam_image = read_image(
        gradcam_path
    )

    shap_image = read_image(
        shap_path
    )

    comparison_image = read_image(
        comparison_path
    )


    # ========================================================
    # FIGURE
    # ========================================================

    fig = plt.figure(
        figsize=(18, 12)
    )

    grid = fig.add_gridspec(
        3,
        4,
        height_ratios=[
            3.0,
            2.2,
            1.5
        ],
        hspace=0.42,
        wspace=0.25
    )


    # ========================================================
    # 1 ORIGINAL
    # ========================================================

    ax = fig.add_subplot(
        grid[0, 0]
    )

    ax.imshow(
        np.clip(
            original,
            0,
            1
        )
    )

    ax.set_title(
        "1. ORIGINAL IMAGE",
        fontsize=13,
        fontweight="bold"
    )

    ax.axis("off")


    # ========================================================
    # 2 BEFORE
    # ========================================================

    ax = fig.add_subplot(
        grid[0, 1]
    )

    ax.imshow(
        np.clip(
            original,
            0,
            1
        )
    )

    ax.set_title(
        "2. BEFORE — BASELINE CNN",
        fontsize=13,
        fontweight="bold"
    )

    before_status = (
        "CORRECT"
        if before_index == actual_index
        else "WRONG"
    )

    ax.text(
        0.5,
        -0.08,
        (
            f"Actual: {actual}\n"
            f"Prediction: {before}\n"
            f"Confidence: {before_conf:.2%}\n"
            f"Status: {before_status}"
        ),
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=9
    )

    ax.axis("off")


    # ========================================================
    # 3 EXISTING GRAD-CAM
    # ========================================================

    ax = fig.add_subplot(
        grid[0, 2]
    )

    if gradcam_image is not None:

        ax.imshow(
            gradcam_image
        )

    else:

        ax.text(
            0.5,
            0.5,
            "EXISTING GRAD-CAM\nNOT FOUND",
            ha="center",
            va="center",
            fontsize=11
        )

    ax.set_title(
        "3. GRAD-CAM — EXISTING",
        fontsize=13,
        fontweight="bold"
    )

    ax.axis("off")


    # ========================================================
    # 4 EXISTING SHAP
    # ========================================================

    ax = fig.add_subplot(
        grid[0, 3]
    )

    if shap_image is not None:

        ax.imshow(
            shap_image
        )

    else:

        ax.text(
            0.5,
            0.5,
            "EXISTING SHAP\nNOT FOUND",
            ha="center",
            va="center",
            fontsize=11
        )

    ax.set_title(
        "4. SHAP — EXISTING",
        fontsize=13,
        fontweight="bold"
    )

    ax.axis("off")


    # ========================================================
    # ERROR DETAILS
    # ========================================================

    ax = fig.add_subplot(
        grid[1, 0:2]
    )

    ax.axis("off")

    details = (
        "ERROR DETAILS\n\n"
        f"Sample Index      : {sample_index}\n"
        f"Actual Breed      : {actual}\n"
        f"Before Prediction : {before}\n"
        f"Before Confidence : {before_conf:.2%}\n\n"
        f"After Prediction  : {after}\n"
        f"After Confidence  : {after_conf:.2%}\n"
        f"Error Category    : {category}\n"
        f"Prediction Change : {change}"
    )

    ax.text(
        0.02,
        0.95,
        details,
        transform=ax.transAxes,
        va="top",
        fontsize=10
    )


    # ========================================================
    # MITIGATION
    # ========================================================

    ax = fig.add_subplot(
        grid[1, 2:4]
    )

    ax.axis("off")

    mitigation = (
        "MITIGATION ALGORITHM\n\n"
        "MobileNetV2 Transfer Learning\n\n"
        "• ImageNet pretrained features\n"
        "• Classification-head training\n"
        "• Fine-tuning of later layers\n"
        "• Same untouched test image evaluated\n"
        "  after mitigation\n\n"
        "This frame uses the saved real model result."
    )

    ax.text(
        0.02,
        0.95,
        mitigation,
        transform=ax.transAxes,
        va="top",
        fontsize=10
    )


    # ========================================================
    # BEFORE → AFTER COMPARISON
    # ========================================================

    ax = fig.add_subplot(
        grid[2, :]
    )

    ax.axis("off")

    comparison_text = (
        "BEFORE → AFTER COMPARISON\n\n"
        f"Actual: {actual}\n\n"
        f"BEFORE: {before} "
        f"({before_conf:.2%})\n"
        f"AFTER:  {after} "
        f"({after_conf:.2%})\n\n"
        f"REAL CHANGE: {change}\n"
        f"STATUS: {status}"
    )

    ax.text(
        0.50,
        0.50,
        comparison_text,
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=12,
        fontweight="bold"
    )


    # ========================================================
    # MAIN TITLE
    # ========================================================

    fig.suptitle(
        (
            f"VIVA PROOF — CASE {rank} | "
            f"SAMPLE {sample_index}"
        ),
        fontsize=18,
        fontweight="bold"
    )


    # ========================================================
    # SAVE
    # ========================================================

    filename = (
        f"case_{rank:02d}"
        f"_sample_{sample_index:03d}.png"
    )

    output_path = os.path.join(
        OUTPUT_DIR,
        filename
    )

    plt.savefig(
        output_path,
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(
        "[SAVED]",
        output_path
    )

    return {
        "case": rank,
        "sample_index": sample_index,
        "actual": actual,
        "before_prediction": before,
        "before_confidence": before_conf,
        "after_prediction": after,
        "after_confidence": after_conf,
        "error_category": category,
        "prediction_change": change,
        "status": status,
        "gradcam_file": gradcam_path,
        "shap_file": shap_path,
        "comparison_file": comparison_path,
        "proof_file": output_path
    }


# ============================================================
# GENERATE TOP 10
# ============================================================

print()
print("=" * 75)
print("ASSEMBLING EXISTING REAL EVIDENCE")
print("=" * 75)

records = []

for rank, sample_index in enumerate(
    top10_indices,
    start=1
):

    try:

        result = create_viva_frame(
            rank,
            int(sample_index)
        )

        records.append(
            result
        )

    except Exception as error:

        print()
        print(
            f"[ERROR] Case {rank} failed"
        )

        print(
            repr(error)
        )


# ============================================================
# SAVE CSV
# ============================================================

if records:

    dataframe = pd.DataFrame(
        records
    )

    dataframe.to_csv(
        CSV_PATH,
        index=False
    )

    print()
    print(
        "[SAVED CSV]",
        CSV_PATH
    )


# ============================================================
# FINAL SUMMARY
# ============================================================

print()
print("=" * 75)
print("VIVA PROOF ASSEMBLY COMPLETED")
print("=" * 75)

print(
    "Successful proof images:",
    len(records)
)

print(
    "Output folder:",
    OUTPUT_DIR
)

print()
print("Each frame contains:")

print("1. Original image")
print("2. Real baseline prediction")
print("3. EXISTING Grad-CAM")
print("4. EXISTING SHAP")
print("5. Real error details")
print("6. Mitigation algorithm")
print("7. Real Before → After result")
print("8. HANDLED / STILL WRONG status")

print()
print("NO Grad-CAM was regenerated.")
print("NO SHAP was regenerated.")
print("NO prediction was manually assigned.")

print("=" * 75)