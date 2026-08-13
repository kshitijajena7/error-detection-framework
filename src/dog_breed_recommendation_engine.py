"""
dog_breed_recommendation_engine.py

Dog-breed-specific mitigation recommendation engine.

Input:
    results/dog_breed/categorised_failures.csv

Output:
    results/dog_breed/dog_breed_recommendations.csv
    results/dog_breed/dog_breed_recommendation_summary.csv
    results/dog_breed/dog_breed_recommendation_summary.json
    results/dog_breed/dog_breed_recommendation_report.txt

Designed for the 9-category dog-breed error taxonomy:
1. Similar Breed Error
2. High Confidence Wrong Prediction
3. Low Confidence Error
4. Ambiguous Image Error
5. Rare Class Error
6. Background Confusion Error
7. Pose / Occlusion Error
8. Image Quality Error
9. Other Classification Error
"""

import os
import json
import pandas as pd


PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

RESULTS_DIR = os.path.join(
    PROJECT_ROOT,
    "results",
    "dog_breed"
)

INPUT_PATH = os.path.join(
    RESULTS_DIR,
    "categorised_failures.csv"
)


RECOMMENDATIONS = {

    "Similar Breed Error": {
        "cause": (
            "The model confuses dog breeds with visually similar "
            "appearance, body structure, coat pattern, or facial features."
        ),
        "recommendation": (
            "Increase training examples for visually similar breeds, "
            "apply targeted augmentation, and use hard-example mining "
            "for frequently confused breed pairs."
        ),
        "strategy": (
            "Similar-breed augmentation + hard-example mining"
        ),
    },

    "High Confidence Wrong Prediction": {
        "cause": (
            "The model produces an incorrect breed prediction with "
            "high confidence, indicating possible overconfidence."
        ),
        "recommendation": (
            "Apply confidence calibration, collect additional difficult "
            "examples, and train on confidently misclassified images."
        ),
        "strategy": (
            "Confidence calibration + hard-example training"
        ),
    },

    "Low Confidence Error": {
        "cause": (
            "The model is uncertain while making an incorrect breed "
            "prediction, suggesting weak or insufficient visual evidence."
        ),
        "recommendation": (
            "Add representative training images, use stronger but "
            "realistic augmentation, and include difficult examples "
            "during training."
        ),
        "strategy": (
            "Difficult-sample augmentation + representative data"
        ),
    },

    "Ambiguous Image Error": {
        "cause": (
            "The visual evidence does not clearly distinguish the "
            "correct dog breed from competing breeds."
        ),
        "recommendation": (
            "Increase the diversity of ambiguous examples and use "
            "augmentation that preserves breed-defining features."
        ),
        "strategy": (
            "Ambiguous-example augmentation + robust feature learning"
        ),
    },

    "Rare Class Error": {
        "cause": (
            "The affected breed has comparatively weaker representation "
            "or lower recall in the evaluation data."
        ),
        "recommendation": (
            "Use class-aware sampling, targeted augmentation, and "
            "additional examples for underrepresented or difficult breeds."
        ),
        "strategy": (
            "Class balancing + targeted breed augmentation"
        ),
    },

    "Background Confusion Error": {
        "cause": (
            "The model may be relying on background or contextual "
            "information instead of breed-specific visual features."
        ),
        "recommendation": (
            "Increase background diversity, use random cropping and "
            "object-focused augmentation, and encourage attention to "
            "the dog itself."
        ),
        "strategy": (
            "Background variation + object-focused learning"
        ),
    },

    "Pose / Occlusion Error": {
        "cause": (
            "The dog is viewed from a difficult pose or important "
            "breed-defining regions are partially hidden."
        ),
        "recommendation": (
            "Add training images covering different poses and partial "
            "occlusions, and use realistic geometric augmentation."
        ),
        "strategy": (
            "Pose diversity + occlusion-aware augmentation"
        ),
    },

    "Image Quality Error": {
        "cause": (
            "Low resolution, blur, poor lighting, compression, or "
            "other image-quality issues reduce useful visual information."
        ),
        "recommendation": (
            "Improve image-quality preprocessing and include realistic "
            "blur, brightness, contrast, and resolution variations during training."
        ),
        "strategy": (
            "Image-quality preprocessing + robustness augmentation"
        ),
    },

    "Other Classification Error": {
        "cause": (
            "The failure does not clearly match the other defined "
            "taxonomy categories."
        ),
        "recommendation": (
            "Inspect these samples using Grad-CAM and SHAP, identify "
            "recurring visual patterns, and refine the taxonomy or training "
            "data based on the observed causes."
        ),
        "strategy": (
            "Grad-CAM/SHAP review + targeted error analysis"
        ),
    },
}


CATEGORY_ORDER = [
    "Similar Breed Error",
    "High Confidence Wrong Prediction",
    "Low Confidence Error",
    "Ambiguous Image Error",
    "Rare Class Error",
    "Background Confusion Error",
    "Pose / Occlusion Error",
    "Image Quality Error",
    "Other Classification Error",
]


def generate_recommendations():
    """Generate detailed and category-level dog-breed recommendations."""

    print("\n" + "=" * 70)
    print("DOG BREED FAILURE MITIGATION RECOMMENDATION ENGINE")
    print("=" * 70)

    if not os.path.exists(INPUT_PATH):
        raise FileNotFoundError(
            f"\nInput file not found:\n{INPUT_PATH}\n\n"
            "Run first:\n"
            "python src\\dog_breed_error_taxonomy.py"
        )

    print(f"[INFO] Loading taxonomy results...")
    print(f"[INFO] Input: {INPUT_PATH}")

    df = pd.read_csv(INPUT_PATH)

    if "error_category" not in df.columns:
        raise ValueError(
            "Column 'error_category' is missing from "
            "categorised_failures.csv"
        )

    if len(df) == 0:
        raise ValueError(
            "No failures found in categorised_failures.csv."
        )

    print(f"[INFO] Misclassified samples: {len(df)}")

    # ---------------------------------------------------------
    # Add recommendation information to every failed sample
    # ---------------------------------------------------------

    df["failure_cause"] = df["error_category"].map(
        lambda category: RECOMMENDATIONS.get(
            category,
            {}
        ).get(
            "cause",
            "Unknown failure category."
        )
    )

    df["recommendation"] = df["error_category"].map(
        lambda category: RECOMMENDATIONS.get(
            category,
            {}
        ).get(
            "recommendation",
            "No recommendation available."
        )
    )

    df["mitigation_strategy"] = df["error_category"].map(
        lambda category: RECOMMENDATIONS.get(
            category,
            {}
        ).get(
            "strategy",
            "Unknown strategy."
        )
    )

    detailed_path = os.path.join(
        RESULTS_DIR,
        "dog_breed_recommendations.csv"
    )

    df.to_csv(
        detailed_path,
        index=False
    )

    # ---------------------------------------------------------
    # Category-level summary
    # ---------------------------------------------------------

    counts = (
        df["error_category"]
        .value_counts()
        .to_dict()
    )

    total_failures = len(df)

    summary_rows = []

    for category in CATEGORY_ORDER:

        count = int(counts.get(category, 0))
        percentage = (
            count / total_failures * 100
            if total_failures > 0
            else 0.0
        )

        info = RECOMMENDATIONS[category]

        summary_rows.append({
            "error_category": category,
            "failure_count": count,
            "percentage": round(percentage, 2),
            "failure_cause": info["cause"],
            "mitigation_strategy": info["strategy"],
            "recommendation": info["recommendation"],
        })

    summary = pd.DataFrame(summary_rows)

    summary_path = os.path.join(
        RESULTS_DIR,
        "dog_breed_recommendation_summary.csv"
    )

    summary.to_csv(
        summary_path,
        index=False
    )

    # ---------------------------------------------------------
    # JSON summary
    # ---------------------------------------------------------

    json_data = {
        "dataset": "Dog Breed Dataset",
        "total_failures": total_failures,
        "taxonomy_categories": len(CATEGORY_ORDER),
        "recommendations": []
    }

    for row in summary_rows:
        json_data["recommendations"].append({
            "error_category": row["error_category"],
            "failure_count": row["failure_count"],
            "percentage": row["percentage"],
            "failure_cause": row["failure_cause"],
            "mitigation_strategy": row["mitigation_strategy"],
            "recommendation": row["recommendation"],
        })

    json_path = os.path.join(
        RESULTS_DIR,
        "dog_breed_recommendation_summary.json"
    )

    with open(
        json_path,
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            json_data,
            f,
            indent=4,
            ensure_ascii=False
        )

    # ---------------------------------------------------------
    # Text report
    # ---------------------------------------------------------

    report_path = os.path.join(
        RESULTS_DIR,
        "dog_breed_recommendation_report.txt"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as f:

        f.write("=" * 70 + "\n")
        f.write("DOG BREED FAILURE MITIGATION RECOMMENDATION REPORT\n")
        f.write("=" * 70 + "\n\n")

        f.write(
            f"Total misclassified samples: {total_failures}\n"
        )

        f.write(
            f"Taxonomy categories: {len(CATEGORY_ORDER)}\n\n"
        )

        for row in summary_rows:

            f.write("-" * 70 + "\n")
            f.write(
                f"Category: {row['error_category']}\n"
            )
            f.write(
                f"Failures: {row['failure_count']}\n"
            )
            f.write(
                f"Percentage: {row['percentage']:.2f}%\n"
            )
            f.write(
                f"Cause: {row['failure_cause']}\n"
            )
            f.write(
                f"Strategy: {row['mitigation_strategy']}\n"
            )
            f.write(
                f"Recommendation: {row['recommendation']}\n\n"
            )

    # ---------------------------------------------------------
    # Console output
    # ---------------------------------------------------------

    print("\n" + "=" * 70)
    print("RECOMMENDATION SUMMARY")
    print("=" * 70)

    for row in summary_rows:

        if row["failure_count"] > 0:

            print(
                f"\n{row['error_category']}"
            )

            print(
                f"  Failures    : {row['failure_count']}"
            )

            print(
                f"  Percentage  : "
                f"{row['percentage']:.2f}%"
            )

            print(
                f"  Strategy    : "
                f"{row['mitigation_strategy']}"
            )

            print(
                f"  Action      : "
                f"{row['recommendation']}"
            )

    print("\n" + "=" * 70)
    print("[SAVED] Detailed recommendations:")
    print(detailed_path)

    print("[SAVED] Recommendation summary:")
    print(summary_path)

    print("[SAVED] JSON summary:")
    print(json_path)

    print("[SAVED] Text report:")
    print(report_path)

    print("=" * 70)

    return df, summary


if __name__ == "__main__":
    generate_recommendations()