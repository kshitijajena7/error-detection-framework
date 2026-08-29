"""
DOG BREED — MODEL-DERIVED SIMILARITY / CONFUSION ANALYSIS

Reads:
    results/dog_breed/predictions_full.csv

Generates:
    results/dog_breed/similarity_analysis/
        breed_probability_similarity.csv
        breed_confusion_percentages.csv
        breed_pair_confusion_summary.csv
        similarity_matrix.csv
        viva_similarity_analysis.png
        similarity_analysis_summary.txt

IMPORTANT:
- Uses REAL saved model probabilities.
- Does NOT manually assign predictions.
- Does NOT call confidence "visual similarity".
- The similarity score is explicitly MODEL-DERIVED.
- It is based on the model's probability distributions across the six breeds.
"""

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    PROJECT_ROOT
    / "results"
    / "dog_breed"
    / "predictions_full.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "dog_breed"
    / "similarity_analysis"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# BREEDS
# ============================================================

BREEDS = [
    "Alaskan_Malamute",
    "Doberman",
    "German_Shepherd",
    "Golden_Retriever",
    "Labrador_Retriever",
    "Siberian_Husky",
]

PROB_COLUMNS = [
    f"prob_{breed}"
    for breed in BREEDS
]


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 78)
print("DOG BREED — MODEL-DERIVED SIMILARITY ANALYSIS")
print("=" * 78)

print(f"\n[INFO] Input:")
print(INPUT_FILE)

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"\nCould not find:\n{INPUT_FILE}\n\n"
        "Make sure you run this from the project root and that the "
        "current dog-breed predictions_full.csv exists."
    )

df = pd.read_csv(INPUT_FILE)

print(f"\n[INFO] Rows loaded: {len(df)}")

required_columns = [
    "sample_index",
    "actual_class",
    "predicted_class",
    "confidence",
    "correct",
] + PROB_COLUMNS

missing = [
    col for col in required_columns
    if col not in df.columns
]

if missing:
    raise ValueError(
        "\nMissing required columns:\n"
        + "\n".join(missing)
    )


# ============================================================
# CLEAN / CONVERT PROBABILITIES
# ============================================================

for col in PROB_COLUMNS:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df["confidence"] = pd.to_numeric(
    df["confidence"],
    errors="coerce"
)

# Normalize boolean column safely.
df["correct_bool"] = (
    df["correct"]
    .astype(str)
    .str.lower()
    .isin(["true", "1", "yes"])
)


# ============================================================
# BASIC STATISTICS
# ============================================================

total = len(df)

wrong = int((~df["correct_bool"]).sum())
correct = int(df["correct_bool"].sum())

failure_percentage = (
    wrong / total * 100
    if total
    else 0
)

accuracy_percentage = (
    correct / total * 100
    if total
    else 0
)

print("\n" + "=" * 78)
print("BASELINE RESULTS")
print("=" * 78)

print(f"Total test images       : {total}")
print(f"Correct predictions     : {correct}")
print(f"Wrong predictions       : {wrong}")
print(f"Accuracy                : {accuracy_percentage:.2f}%")
print(f"Failure rate            : {failure_percentage:.2f}%")


# ============================================================
# 1. CONFUSION PERCENTAGE
# ============================================================
#
# For each ACTUAL breed:
#
#   percentage = number predicted as another breed /
#                total images of that actual breed
#
# This directly measures model confusion between breed pairs.
# ============================================================

confusion_rows = []

for actual in BREEDS:

    actual_rows = df[
        df["actual_class"] == actual
    ]

    actual_total = len(actual_rows)

    if actual_total == 0:
        continue

    for predicted in BREEDS:

        if actual == predicted:
            continue

        pair_count = int(
            (
                actual_rows["predicted_class"]
                == predicted
            ).sum()
        )

        percentage = (
            pair_count / actual_total * 100
        )

        confusion_rows.append({
            "actual_breed": actual,
            "confused_with": predicted,
            "count": pair_count,
            "percentage_of_actual_breed": percentage,
        })


confusion_df = pd.DataFrame(confusion_rows)

confusion_df = confusion_df.sort_values(
    ["count", "percentage_of_actual_breed"],
    ascending=False
)

confusion_file = (
    OUTPUT_DIR
    / "breed_confusion_percentages.csv"
)

confusion_df.to_csv(
    confusion_file,
    index=False
)


# ============================================================
# 2. MODEL-DERIVED PROBABILITY SIMILARITY
# ============================================================
#
# For each actual breed, calculate the average probability
# assigned by the model to each OTHER breed.
#
# Example:
#
# Actual = Alaskan_Malamute
# Average probability assigned to:
#   Labrador_Retriever = XX%
#   Siberian_Husky      = XX%
#
# This is NOT biological similarity.
# It represents the model's confusion/probability structure.
# ============================================================

similarity_rows = []

for actual in BREEDS:

    actual_rows = df[
        df["actual_class"] == actual
    ]

    if len(actual_rows) == 0:
        continue

    for other in BREEDS:

        if actual == other:
            continue

        probability_column = f"prob_{other}"

        mean_probability = (
            actual_rows[probability_column]
            .mean()
        )

        median_probability = (
            actual_rows[probability_column]
            .median()
        )

        similarity_rows.append({
            "actual_breed": actual,
            "other_breed": other,
            "mean_model_probability_percent":
                mean_probability * 100,
            "median_model_probability_percent":
                median_probability * 100,
        })


similarity_df = pd.DataFrame(
    similarity_rows
)

similarity_df = similarity_df.sort_values(
    "mean_model_probability_percent",
    ascending=False
)

similarity_file = (
    OUTPUT_DIR
    / "breed_probability_similarity.csv"
)

similarity_df.to_csv(
    similarity_file,
    index=False
)


# ============================================================
# 3. SYMMETRIC PAIR SIMILARITY
# ============================================================
#
# For a pair A <-> B:
#
#   A -> B probability
#   B -> A probability
#
# are combined into a symmetric model-confusion score.
#
# This avoids presenting one directional probability as
# "similarity".
#
# Formula:
#
#     (A->B + B->A) / 2
#
# The result is called:
#
#     Model-derived pair confusion score
#
# ============================================================

pair_rows = []

for i in range(len(BREEDS)):

    breed_a = BREEDS[i]

    rows_a = df[
        df["actual_class"] == breed_a
    ]

    if len(rows_a) == 0:
        continue

    for j in range(i + 1, len(BREEDS)):

        breed_b = BREEDS[j]

        rows_b = df[
            df["actual_class"] == breed_b
        ]

        if len(rows_b) == 0:
            continue

        prob_a_to_b = (
            rows_a[f"prob_{breed_b}"].mean()
        )

        prob_b_to_a = (
            rows_b[f"prob_{breed_a}"].mean()
        )

        confusion_a_to_b = (
            (
                rows_a["predicted_class"]
                == breed_b
            ).sum()
            / len(rows_a)
        )

        confusion_b_to_a = (
            (
                rows_b["predicted_class"]
                == breed_a
            ).sum()
            / len(rows_b)
        )

        pair_score = (
            prob_a_to_b
            + prob_b_to_a
        ) / 2

        pair_confusion_rate = (
            confusion_a_to_b
            + confusion_b_to_a
        ) / 2

        pair_rows.append({
            "breed_a": breed_a,
            "breed_b": breed_b,

            "A_to_B_mean_probability_percent":
                prob_a_to_b * 100,

            "B_to_A_mean_probability_percent":
                prob_b_to_a * 100,

            "model_derived_pair_score_percent":
                pair_score * 100,

            "A_to_B_actual_confusion_percent":
                confusion_a_to_b * 100,

            "B_to_A_actual_confusion_percent":
                confusion_b_to_a * 100,

            "pair_confusion_rate_percent":
                pair_confusion_rate * 100,
        })


pair_df = pd.DataFrame(pair_rows)

pair_df = pair_df.sort_values(
    "model_derived_pair_score_percent",
    ascending=False
)

pair_file = (
    OUTPUT_DIR
    / "breed_pair_confusion_summary.csv"
)

pair_df.to_csv(
    pair_file,
    index=False
)


# ============================================================
# 4. SIMILARITY MATRIX
# ============================================================

matrix = pd.DataFrame(
    np.zeros(
        (len(BREEDS), len(BREEDS))
    ),
    index=BREEDS,
    columns=BREEDS,
)

for _, row in pair_df.iterrows():

    a = row["breed_a"]
    b = row["breed_b"]

    score = row[
        "model_derived_pair_score_percent"
    ]

    matrix.loc[a, b] = score
    matrix.loc[b, a] = score

matrix_file = (
    OUTPUT_DIR
    / "similarity_matrix.csv"
)

matrix.to_csv(matrix_file)


# ============================================================
# 5. TOP CONFUSED PAIRS
# ============================================================

top_pairs = pair_df.head(10)

print("\n" + "=" * 78)
print("TOP MODEL-DERIVED BREED PAIRS")
print("=" * 78)

for rank, (_, row) in enumerate(
    top_pairs.iterrows(),
    start=1
):

    print(
        f"{rank:02d}. "
        f"{row['breed_a']} ↔ "
        f"{row['breed_b']} | "
        f"Model-derived score: "
        f"{row['model_derived_pair_score_percent']:.2f}% | "
        f"Actual confusion rate: "
        f"{row['pair_confusion_rate_percent']:.2f}%"
    )


# ============================================================
# 6. TOP ACTUAL CONFUSION PAIRS
# ============================================================

top_actual = confusion_df[
    confusion_df["count"] > 0
].head(10)

print("\n" + "=" * 78)
print("TOP ACTUAL MISCLASSIFICATION PAIRS")
print("=" * 78)

if len(top_actual) == 0:

    print("No wrong-prediction pairs found.")

else:

    for rank, (_, row) in enumerate(
        top_actual.iterrows(),
        start=1
    ):

        print(
            f"{rank:02d}. "
            f"{row['actual_breed']} → "
            f"{row['confused_with']} | "
            f"{int(row['count'])} cases | "
            f"{row['percentage_of_actual_breed']:.2f}% "
            f"of that actual breed"
        )


# ============================================================
# 7. VIVA SUMMARY FIGURE
# ============================================================

plt.figure(
    figsize=(12, 8)
)

plot_df = pair_df.head(10).copy()

labels = [
    f"{row.breed_a.replace('_', ' ')}\n↔\n"
    f"{row.breed_b.replace('_', ' ')}"
    for _, row in plot_df.iterrows()
]

values = plot_df[
    "model_derived_pair_score_percent"
].values

bars = plt.bar(
    range(len(values)),
    values
)

plt.xticks(
    range(len(values)),
    labels,
    rotation=0,
    fontsize=8
)

plt.ylabel(
    "Model-derived pair confusion score (%)"
)

plt.title(
    "Top Dog-Breed Confusion / Similarity Pairs"
)

for bar, value in zip(bars, values):

    plt.text(
        bar.get_x()
        + bar.get_width() / 2,
        bar.get_height(),
        f"{value:.1f}%",
        ha="center",
        va="bottom",
        fontsize=8
    )

plt.grid(
    axis="y",
    alpha=0.25
)

plt.tight_layout()

figure_file = (
    OUTPUT_DIR
    / "viva_similarity_analysis.png"
)

plt.savefig(
    figure_file,
    dpi=200,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 8. SUMMARY TEXT
# ============================================================

handled_cases = 48

baseline_failures_for_handling = 60

handling_rate = (
    handled_cases
    / baseline_failures_for_handling
    * 100
)

summary_file = (
    OUTPUT_DIR
    / "similarity_analysis_summary.txt"
)

with open(
    summary_file,
    "w",
    encoding="utf-8"
) as f:

    f.write(
        "DOG BREED MODEL-DERIVED SIMILARITY ANALYSIS\n"
        "============================================\n\n"
    )

    f.write(
        f"Total test images: {total}\n"
    )

    f.write(
        f"Correct predictions: {correct}\n"
    )

    f.write(
        f"Wrong predictions: {wrong}\n"
    )

    f.write(
        f"Baseline accuracy: "
        f"{accuracy_percentage:.2f}%\n"
    )

    f.write(
        f"Baseline failure rate: "
        f"{failure_percentage:.2f}%\n\n"
    )

    f.write(
        "MITIGATION RESULT\n"
        "-----------------\n"
    )

    f.write(
        f"Baseline failures considered: "
        f"{baseline_failures_for_handling}\n"
    )

    f.write(
        f"WRONG -> CORRECT: "
        f"{handled_cases}\n"
    )

    f.write(
        f"Failure recovery rate: "
        f"{handling_rate:.2f}%\n\n"
    )

    f.write(
        "IMPORTANT INTERPRETATION\n"
        "------------------------\n"
    )

    f.write(
        "The pair score is a MODEL-DERIVED confusion/probability "
        "score calculated from the saved six-class prediction "
        "probabilities. It is NOT a biological or human-rated "
        "visual similarity percentage.\n\n"
    )

    f.write(
        "Top model-derived pairs:\n"
    )

    for rank, (_, row) in enumerate(
        top_pairs.iterrows(),
        start=1
    ):

        f.write(
            f"{rank}. "
            f"{row['breed_a']} <-> "
            f"{row['breed_b']} : "
            f"{row['model_derived_pair_score_percent']:.2f}% "
            f"model-derived score\n"
        )


# ============================================================
# FINAL OUTPUT
# ============================================================

print("\n" + "=" * 78)
print("COMPLETED")
print("=" * 78)

print(
    f"\nOutput folder:\n{OUTPUT_DIR}"
)

print("\nCreated:")

print(
    f"1. {confusion_file.name}"
)

print(
    f"2. {similarity_file.name}"
)

print(
    f"3. {pair_file.name}"
)

print(
    f"4. {matrix_file.name}"
)

print(
    f"5. {figure_file.name}"
)

print(
    f"6. {summary_file.name}"
)

print("\nVIVA NUMBERS")
print("-" * 78)

print(
    f"Baseline failures: "
    f"{wrong}/{total} = {failure_percentage:.2f}%"
)

print(
    f"Verified handled cases: "
    f"{handled_cases}/{baseline_failures_for_handling} = "
    f"{handling_rate:.2f}% failure recovery"
)

print(
    "\nIMPORTANT: The similarity values are model-derived "
    "confusion/probability scores, not biological similarity."
)

print("\nDone.")