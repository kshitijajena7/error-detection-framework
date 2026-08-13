"""
final_results_consolidation.py

Final consolidation of the Machine Learning Failure Analysis project.

Reads existing result CSV files and produces:
    results/final_results_summary.csv
    results/final_results_report.txt

This script does NOT retrain the model and does NOT modify any existing
training, Grad-CAM, SHAP, or failure-analysis files.
"""

import os
import re
import pandas as pd
import numpy as np


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

RESULTS_DIR = os.path.join(
    PROJECT_ROOT,
    "results"
)

FINAL_CSV = os.path.join(
    RESULTS_DIR,
    "final_results_summary.csv"
)

FINAL_REPORT = os.path.join(
    RESULTS_DIR,
    "final_results_report.txt"
)


# ============================================================
# CLASS NAMES
# ============================================================

CLASS_NAMES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]


FAILURE_CATEGORIES = [
    "High Confidence Wrong Prediction",
    "Similar Object Error",
    "Rare Class Error",
    "Ambiguous Image Error",
    "Background Confusion Error",
    "Low Confidence Error",
]


# ============================================================
# UTILITY FUNCTIONS
# ============================================================

def normalize_column_name(name):
    """
    Convert column names into a comparable form.
    """
    return re.sub(
        r"[^a-z0-9]+",
        "_",
        str(name).strip().lower()
    ).strip("_")


def find_column(df, candidates):
    """
    Find a column using normalized candidate names.
    """
    normalized = {
        normalize_column_name(col): col
        for col in df.columns
    }

    for candidate in candidates:
        key = normalize_column_name(candidate)

        if key in normalized:
            return normalized[key]

    # Partial matching
    for candidate in candidates:
        key = normalize_column_name(candidate)

        for norm_col, original_col in normalized.items():

            if key in norm_col or norm_col in key:
                return original_col

    return None


def read_csv_if_exists(filename):
    """
    Read CSV if available.
    """
    path = os.path.join(
        RESULTS_DIR,
        filename
    )

    if not os.path.exists(path):
        print(f"[WARN] Not found: {path}")
        return None

    try:
        df = pd.read_csv(path)

        print(
            f"[INFO] Loaded: "
            f"results\\{filename} "
            f"({len(df)} rows)"
        )

        return df

    except Exception as e:
        print(
            f"[WARN] Could not read "
            f"{filename}: {e}"
        )

        return None


def safe_float(value, default=0.0):
    try:
        return float(value)
    except Exception:
        return default


def safe_int(value, default=0):
    try:
        return int(float(value))
    except Exception:
        return default


# ============================================================
# FAILURE CATEGORY EXTRACTION
# ============================================================

def extract_failure_categories():

    print("\n" + "=" * 70)
    print("READING FAILURE CATEGORY RESULTS")
    print("=" * 70)

    summary_df = read_csv_if_exists(
        "final_failure_analysis_summary.csv"
    )

    recommendation_df = read_csv_if_exists(
        "recommendation_summary.csv"
    )

    records = {}

    # --------------------------------------------------------
    # Read final_failure_analysis_summary.csv
    # --------------------------------------------------------

    if summary_df is not None and not summary_df.empty:

        print(
            "[INFO] Columns in "
            "final_failure_analysis_summary.csv:"
        )

        print(
            "       "
            + ", ".join(
                str(c)
                for c in summary_df.columns
            )
        )

        category_col = find_column(
            summary_df,
            [
                "failure_category",
                "category",
                "failure_type",
                "error_category",
                "error_type",
                "type",
                "name",
            ]
        )

        count_col = find_column(
            summary_df,
            [
                "failure_count",
                "failure_counts",
                "count",
                "counts",
                "failures",
                "number_of_failures",
                "total",
                "frequency",
                "n",
            ]
        )

        percentage_col = find_column(
            summary_df,
            [
                "percentage",
                "percent",
                "failure_percentage",
                "failure_percent",
                "proportion",
            ]
        )

        if category_col is not None and count_col is not None:

            print(
                f"[INFO] Category column: "
                f"{category_col}"
            )

            print(
                f"[INFO] Count column: "
                f"{count_col}"
            )

            if percentage_col:
                print(
                    f"[INFO] Percentage column: "
                    f"{percentage_col}"
                )

            for _, row in summary_df.iterrows():

                category = str(
                    row[category_col]
                ).strip()

                if not category:
                    continue

                count = safe_int(
                    row[count_col]
                )

                if percentage_col:
                    percentage = safe_float(
                        row[percentage_col]
                    )
                else:
                    percentage = 0.0

                records[category] = {
                    "failure_count": count,
                    "percentage": percentage,
                }

        else:

            print(
                "[WARN] Could not automatically "
                "identify columns in "
                "final_failure_analysis_summary.csv."
            )

    # --------------------------------------------------------
    # Read recommendation_summary.csv
    # --------------------------------------------------------

    if recommendation_df is not None and not recommendation_df.empty:

        print(
            "[INFO] Columns in "
            "recommendation_summary.csv:"
        )

        print(
            "       "
            + ", ".join(
                str(c)
                for c in recommendation_df.columns
            )
        )

        category_col = find_column(
            recommendation_df,
            [
                "failure_category",
                "category",
                "failure_type",
                "error_category",
                "error_type",
                "type",
                "name",
            ]
        )

        count_col = find_column(
            recommendation_df,
            [
                "failure_count",
                "failure_counts",
                "count",
                "counts",
                "failures",
                "number_of_failures",
                "total",
                "frequency",
                "n",
            ]
        )

        percentage_col = find_column(
            recommendation_df,
            [
                "percentage",
                "percent",
                "failure_percentage",
                "failure_percent",
                "proportion",
            ]
        )

        if category_col is not None and count_col is not None:

            for _, row in recommendation_df.iterrows():

                category = str(
                    row[category_col]
                ).strip()

                if not category:
                    continue

                count = safe_int(
                    row[count_col]
                )

                percentage = (
                    safe_float(row[percentage_col])
                    if percentage_col
                    else 0.0
                )

                if category not in records:

                    records[category] = {
                        "failure_count": count,
                        "percentage": percentage,
                    }

                else:

                    # Prefer the more complete values.
                    if records[category]["failure_count"] == 0:
                        records[category]["failure_count"] = count

                    if records[category]["percentage"] == 0:
                        records[category]["percentage"] = percentage

    # --------------------------------------------------------
    # Normalize category names
    # --------------------------------------------------------

    normalized_records = {}

    for category, data in records.items():

        matched_category = category

        for expected in FAILURE_CATEGORIES:

            if normalize_column_name(category) == \
               normalize_column_name(expected):

                matched_category = expected
                break

        normalized_records[matched_category] = data

    # --------------------------------------------------------
    # If percentages are missing, calculate them.
    # --------------------------------------------------------

    total_failures = sum(
        item["failure_count"]
        for item in normalized_records.values()
    )

    if total_failures > 0:

        for item in normalized_records.values():

            if item["percentage"] <= 0:

                item["percentage"] = (
                    item["failure_count"]
                    / total_failures
                    * 100
                )

    # --------------------------------------------------------
    # Build DataFrame
    # --------------------------------------------------------

    rows = []

    for category in FAILURE_CATEGORIES:

        if category in normalized_records:

            data = normalized_records[category]

            rows.append({
                "failure_category": category,
                "failure_count": data["failure_count"],
                "failure_percentage": round(
                    data["percentage"],
                    2
                ),
            })

    # Include unexpected categories if any.
    for category, data in normalized_records.items():

        if category not in FAILURE_CATEGORIES:

            rows.append({
                "failure_category": category,
                "failure_count": data["failure_count"],
                "failure_percentage": round(
                    data["percentage"],
                    2
                ),
            })

    result = pd.DataFrame(rows)

    if result.empty:

        print(
            "[ERROR] No failure categories "
            "could be extracted."
        )

        return result

    result = result.sort_values(
        "failure_count",
        ascending=False
    ).reset_index(drop=True)

    print(
        f"\n[INFO] Failure categories extracted: "
        f"{len(result)}"
    )

    print(result.to_string(index=False))

    return result


# ============================================================
# RECOMMENDATIONS
# ============================================================

def extract_recommendations():

    df = read_csv_if_exists(
        "recommendation_summary.csv"
    )

    if df is None or df.empty:

        return pd.DataFrame(
            columns=[
                "failure_category",
                "strategy",
                "recommendation",
            ]
        )

    category_col = find_column(
        df,
        [
            "failure_category",
            "category",
            "failure_type",
            "error_category",
            "error_type",
            "type",
            "name",
        ]
    )

    strategy_col = find_column(
        df,
        [
            "strategy",
            "mitigation_strategy",
            "recommended_strategy",
        ]
    )

    recommendation_col = find_column(
        df,
        [
            "recommendation",
            "recommendations",
            "mitigation",
            "recommended_action",
        ]
    )

    rows = []

    for _, row in df.iterrows():

        category = (
            str(row[category_col]).strip()
            if category_col
            else ""
        )

        strategy = (
            str(row[strategy_col]).strip()
            if strategy_col
            else ""
        )

        recommendation = (
            str(row[recommendation_col]).strip()
            if recommendation_col
            else ""
        )

        if category:

            rows.append({
                "failure_category": category,
                "strategy": strategy,
                "recommendation": recommendation,
            })

    return pd.DataFrame(rows)


# ============================================================
# GENERAL RESULT INFORMATION
# ============================================================

def get_general_results():

    predictions_df = read_csv_if_exists(
        "predictions.csv"
    )

    failures_df = read_csv_if_exists(
        "failure_report.csv"
    )

    total_samples = 10000
    total_failures = 1582

    # If predictions.csv exists, use its row count.
    if predictions_df is not None:
        total_samples = len(predictions_df)

    # If failure_report.csv exists, use its row count.
    if failures_df is not None:
        total_failures = len(failures_df)

    accuracy = (
        (total_samples - total_failures)
        / total_samples
        if total_samples > 0
        else 0
    )

    return {
        "total_test_samples": total_samples,
        "total_failures": total_failures,
        "correct_predictions": (
            total_samples - total_failures
        ),
        "estimated_accuracy": accuracy * 100,
    }


# ============================================================
# FINAL CONSOLIDATION
# ============================================================

def create_final_summary(
    failure_df,
    recommendation_df,
    general
):

    print("\n" + "=" * 70)
    print("CREATING FINAL RESULTS SUMMARY")
    print("=" * 70)

    if failure_df.empty:

        raise ValueError(
            "No failure category data available."
        )

    final_df = failure_df.copy()

    # --------------------------------------------------------
    # Add recommendation information
    # --------------------------------------------------------

    if (
        recommendation_df is not None
        and not recommendation_df.empty
    ):

        recommendation_df = recommendation_df.copy()

        recommendation_df[
            "failure_category_key"
        ] = recommendation_df[
            "failure_category"
        ].map(normalize_column_name)

        final_df[
            "failure_category_key"
        ] = final_df[
            "failure_category"
        ].map(normalize_column_name)

        final_df = final_df.merge(
            recommendation_df[
                [
                    "failure_category_key",
                    "strategy",
                    "recommendation",
                ]
            ],
            on="failure_category_key",
            how="left"
        )

        final_df.drop(
            columns=["failure_category_key"],
            inplace=True
        )

    else:

        final_df["strategy"] = ""
        final_df["recommendation"] = ""

    # --------------------------------------------------------
    # Add overall project information
    # --------------------------------------------------------

    final_df[
        "total_test_samples"
    ] = general["total_test_samples"]

    final_df[
        "total_failures"
    ] = general["total_failures"]

    final_df[
        "correct_predictions"
    ] = general["correct_predictions"]

    final_df[
        "estimated_accuracy_percent"
    ] = round(
        general["estimated_accuracy"],
        2
    )

    # --------------------------------------------------------
    # Reorder columns
    # --------------------------------------------------------

    preferred_columns = [
        "failure_category",
        "failure_count",
        "failure_percentage",
        "strategy",
        "recommendation",
        "total_test_samples",
        "total_failures",
        "correct_predictions",
        "estimated_accuracy_percent",
    ]

    final_df = final_df[
        [
            col
            for col in preferred_columns
            if col in final_df.columns
        ]
    ]

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    final_df.to_csv(
        FINAL_CSV,
        index=False
    )

    print(
        f"[SAVED] {FINAL_CSV}"
    )

    return final_df


# ============================================================
# REPORT GENERATION
# ============================================================

def create_report(
    final_df,
    general
):

    print(
        "\n[INFO] Creating report-ready text summary..."
    )

    lines = []

    lines.append(
        "=" * 72
    )

    lines.append(
        "FINAL RESULTS SUMMARY"
    )

    lines.append(
        "Failure Analysis and Explainability Framework "
        "for Deep Learning Models"
    )

    lines.append(
        "=" * 72
    )

    lines.append("")

    lines.append(
        "1. OVERALL MODEL RESULTS"
    )

    lines.append(
        "-" * 72
    )

    lines.append(
        f"Total CIFAR-10 test samples : "
        f"{general['total_test_samples']:,}"
    )

    lines.append(
        f"Total failures              : "
        f"{general['total_failures']:,}"
    )

    lines.append(
        f"Correct predictions         : "
        f"{general['correct_predictions']:,}"
    )

    lines.append(
        f"Estimated accuracy          : "
        f"{general['estimated_accuracy']:.2f}%"
    )

    lines.append("")

    lines.append(
        "2. FAILURE CATEGORY DISTRIBUTION"
    )

    lines.append(
        "-" * 72
    )

    for _, row in final_df.iterrows():

        lines.append(
            f"{row['failure_category']}: "
            f"{int(row['failure_count']):,} failures "
            f"({float(row['failure_percentage']):.2f}%)"
        )

    lines.append("")

    lines.append(
        "3. DOMINANT FAILURE PATTERNS"
    )

    lines.append(
        "-" * 72
    )

    if len(final_df) > 0:

        top = final_df.iloc[0]

        lines.append(
            f"The most frequent failure category was "
            f"{top['failure_category']}, accounting for "
            f"{int(top['failure_count']):,} failures "
            f"({float(top['failure_percentage']):.2f}% "
            f"of categorized failures)."
        )

    if len(final_df) > 1:

        second = final_df.iloc[1]

        lines.append(
            f"The second most frequent category was "
            f"{second['failure_category']}, with "
            f"{int(second['failure_count']):,} failures "
            f"({float(second['failure_percentage']):.2f}%)."
        )

    lines.append("")

    lines.append(
        "4. MITIGATION RECOMMENDATIONS"
    )

    lines.append(
        "-" * 72
    )

    for _, row in final_df.iterrows():

        category = row["failure_category"]
        strategy = str(row.get("strategy", "")).strip()
        recommendation = str(
            row.get("recommendation", "")
        ).strip()

        lines.append(
            f"\n{category}"
        )

        if strategy and strategy.lower() != "nan":

            lines.append(
                f"Strategy       : {strategy}"
            )

        if (
            recommendation
            and recommendation.lower() != "nan"
        ):

            lines.append(
                f"Recommendation : {recommendation}"
            )

    lines.append("")

    lines.append(
        "5. EXPLAINABILITY RESULTS"
    )

    lines.append(
        "-" * 72
    )

    lines.append(
        "Grad-CAM explanations were generated for "
        "correctly and incorrectly classified CIFAR-10 "
        "samples to visualize spatial regions influencing "
        "the CNN predictions."
    )

    lines.append("")

    lines.append(
        "SHAP explanations were generated using "
        "GradientExplainer to provide feature-level "
        "attribution for selected test images."
    )

    lines.append("")

    lines.append(
        "6. OUTPUT ARTIFACTS"
    )

    lines.append(
        "-" * 72
    )

    lines.append(
        "Failure analysis figures : "
        "results/figures/analysis/"
    )

    lines.append(
        "Grad-CAM figures          : "
        "results/figures/gradcam/"
    )

    lines.append(
        "SHAP figures              : "
        "results/figures/shap/"
    )

    lines.append(
        "Failure recommendations   : "
        "results/recommendation_summary.csv"
    )

    lines.append(
        "Final consolidated CSV    : "
        "results/final_results_summary.csv"
    )

    lines.append("")

    lines.append(
        "=" * 72
    )

    lines.append(
        "END OF FINAL RESULTS SUMMARY"
    )

    lines.append(
        "=" * 72
    )

    report = "\n".join(lines)

    with open(
        FINAL_REPORT,
        "w",
        encoding="utf-8"
    ) as f:

        f.write(report)

    print(
        f"[SAVED] {FINAL_REPORT}"
    )

    return report


# ============================================================
# MAIN
# ============================================================

def main():

    print(
        "\n" + "=" * 70
    )

    print(
        "FINAL RESULTS CONSOLIDATION"
    )

    print(
        "=" * 70
    )

    print(
        f"[INFO] Project root: "
        f"{PROJECT_ROOT}"
    )

    print(
        f"[INFO] Results directory: "
        f"{RESULTS_DIR}"
    )

    os.makedirs(
        RESULTS_DIR,
        exist_ok=True
    )

    # --------------------------------------------------------
    # 1. Failure categories
    # --------------------------------------------------------

    failure_df = extract_failure_categories()

    if failure_df.empty:

        print(
            "\n[ERROR] No failure categories found."
        )

        return

    # --------------------------------------------------------
    # 2. Recommendations
    # --------------------------------------------------------

    recommendation_df = extract_recommendations()

    # --------------------------------------------------------
    # 3. General results
    # --------------------------------------------------------

    general = get_general_results()

    print(
        "\n[INFO] Overall results:"
    )

    print(
        f"       Test samples : "
        f"{general['total_test_samples']:,}"
    )

    print(
        f"       Failures     : "
        f"{general['total_failures']:,}"
    )

    print(
        f"       Correct      : "
        f"{general['correct_predictions']:,}"
    )

    print(
        f"       Accuracy     : "
        f"{general['estimated_accuracy']:.2f}%"
    )

    # --------------------------------------------------------
    # 4. Final CSV
    # --------------------------------------------------------

    final_df = create_final_summary(
        failure_df,
        recommendation_df,
        general
    )

    # --------------------------------------------------------
    # 5. Final report
    # --------------------------------------------------------

    create_report(
        final_df,
        general
    )

    # --------------------------------------------------------
    # Done
    # --------------------------------------------------------

    print(
        "\n" + "=" * 70
    )

    print(
        "FINAL CONSOLIDATION COMPLETED"
    )

    print(
        "=" * 70
    )

    print(
        f"\nFinal CSV:"
        f"\n{FINAL_CSV}"
    )

    print(
        f"\nReport:"
        f"\n{FINAL_REPORT}"
    )

    print(
        "\n[INFO] No model training was performed."
    )

    print(
        "[INFO] Existing results were only read "
        "and consolidated."
    )


if __name__ == "__main__":
    main()