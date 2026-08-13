"""
recommendation_engine.py
Generates mitigation recommendations from classified model failures.
"""

import os
import pandas as pd


# ---------------------------------------------------------
# Recommendation rules for the 6 failure categories
# ---------------------------------------------------------

RECOMMENDATIONS = {
    "Similar Object Error": {
        "cause": "The model confuses visually similar classes.",
        "recommendation": (
            "Increase training examples for visually similar classes, "
            "apply targeted data augmentation, and improve feature "
            "discrimination using additional convolutional capacity."
        ),
        "strategy": "Targeted augmentation + discriminative feature learning",
    },

    "High Confidence Wrong Prediction": {
        "cause": "The model makes an incorrect prediction with high confidence.",
        "recommendation": (
            "Use confidence calibration, hard-example mining, and "
            "additional training on confidently misclassified samples."
        ),
        "strategy": "Confidence calibration + hard-example mining",
    },

    "Low Confidence Error": {
        "cause": "The model is uncertain about the incorrect prediction.",
        "recommendation": (
            "Improve training with additional representative examples "
            "and stronger augmentation for difficult samples."
        ),
        "strategy": "Data augmentation + difficult-sample training",
    },

    "Ambiguous Image Error": {
        "cause": "The image provides weak or ambiguous visual evidence.",
        "recommendation": (
            "Use stronger image preprocessing and augmentation while "
            "retaining diverse examples of ambiguous visual patterns."
        ),
        "strategy": "Preprocessing + robust augmentation",
    },

    "Rare Class Error": {
        "cause": "The true class has comparatively low recall.",
        "recommendation": (
            "Increase representation of difficult classes through "
            "class-aware sampling, augmentation, and balanced training."
        ),
        "strategy": "Class balancing + targeted augmentation",
    },

    "Background Confusion Error": {
        "cause": "The model may rely on background/contextual features.",
        "recommendation": (
            "Use background variation, random cropping, and augmentation "
            "to encourage the model to focus on object-relevant features."
        ),
        "strategy": "Background augmentation + object-focused learning",
    },
}


PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

RESULTS_DIR = os.path.join(
    PROJECT_ROOT,
    "results"
)


def generate_recommendations():

    input_path = os.path.join(
        RESULTS_DIR,
        "categorised_failures.csv"
    )

    if not os.path.exists(input_path):
        raise FileNotFoundError(
            "categorised_failures.csv not found. "
            "Run: python src/error_taxonomy.py"
        )

    df = pd.read_csv(input_path)

    if "error_category" not in df.columns:
        raise ValueError(
            "Column 'error_category' not found in categorised_failures.csv"
        )

    # -----------------------------------------------------
    # Create recommendation columns for every failure
    # -----------------------------------------------------

    df["failure_cause"] = df["error_category"].map(
        lambda x: RECOMMENDATIONS.get(
            x,
            {}
        ).get("cause", "Unknown failure type.")
    )

    df["recommendation"] = df["error_category"].map(
        lambda x: RECOMMENDATIONS.get(
            x,
            {}
        ).get("recommendation", "No recommendation available.")
    )

    df["mitigation_strategy"] = df["error_category"].map(
        lambda x: RECOMMENDATIONS.get(
            x,
            {}
        ).get("strategy", "Unknown")
    )

    # -----------------------------------------------------
    # Save detailed recommendations
    # -----------------------------------------------------

    output_path = os.path.join(
        RESULTS_DIR,
        "failure_recommendations.csv"
    )

    df.to_csv(
        output_path,
        index=False
    )

    # -----------------------------------------------------
    # Generate category summary
    # -----------------------------------------------------

    summary = (
        df.groupby("error_category")
        .size()
        .reset_index(name="failure_count")
    )

    summary["percentage"] = (
        summary["failure_count"]
        / len(df)
        * 100
    )

    summary["failure_cause"] = summary[
        "error_category"
    ].map(
        lambda x: RECOMMENDATIONS.get(
            x,
            {}
        ).get("cause", "")
    )

    summary["mitigation_strategy"] = summary[
        "error_category"
    ].map(
        lambda x: RECOMMENDATIONS.get(
            x,
            {}
        ).get("strategy", "")
    )

    summary["recommendation"] = summary[
        "error_category"
    ].map(
        lambda x: RECOMMENDATIONS.get(
            x,
            {}
        ).get("recommendation", "")
    )

    summary = summary.sort_values(
        "failure_count",
        ascending=False
    )

    summary_path = os.path.join(
        RESULTS_DIR,
        "recommendation_summary.csv"
    )

    summary.to_csv(
        summary_path,
        index=False
    )

    # -----------------------------------------------------
    # Console output
    # -----------------------------------------------------

    print("\n" + "=" * 65)
    print("FAILURE MITIGATION RECOMMENDATIONS")
    print("=" * 65)

    for _, row in summary.iterrows():

        print(
            f"\n{row['error_category']}"
        )

        print(
            f"  Failures       : {int(row['failure_count'])}"
        )

        print(
            f"  Percentage     : {row['percentage']:.2f}%"
        )

        print(
            f"  Strategy       : {row['mitigation_strategy']}"
        )

        print(
            f"  Recommendation : {row['recommendation']}"
        )

    print("\n" + "=" * 65)

    print(
        f"Saved detailed recommendations : "
        f"results/failure_recommendations.csv"
    )

    print(
        f"Saved summary                  : "
        f"results/recommendation_summary.csv"
    )

    return df, summary


if __name__ == "__main__":
    generate_recommendations()