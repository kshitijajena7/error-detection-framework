"""
dog_breed_taxonomy_validation.py

Purpose
-------
Validates that all 9 dog-breed failure taxonomy categories can be
recognized by the taxonomy logic.

IMPORTANT
---------
This is a TAXONOMY VALIDATION test.
It does NOT modify:
    - the trained model
    - the 149-image test set
    - predictions_full.csv
    - categorised_failures.csv

Actual model results remain separate from this validation experiment.

Nine taxonomy categories:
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
import numpy as np
import pandas as pd


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

RESULTS_DIR = os.path.join(
    PROJECT_ROOT,
    "results",
    "dog_breed"
)

OUTPUT_DIR = RESULTS_DIR


# ============================================================
# NINE TAXONOMY CATEGORIES
# ============================================================

CATEGORY_NAMES = [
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


# ============================================================
# THRESHOLDS
# ============================================================

HIGH_CONF_THRESHOLD = 0.70
LOW_CONF_THRESHOLD = 0.40
AMBIGUOUS_MARGIN_THRESHOLD = 0.15


# ============================================================
# DOG-BREED SIMILARITY GROUPS
# ============================================================

SIMILAR_BREED_PAIRS = {
    frozenset({"Dachshund", "Poodle"}),
    frozenset({"Dachshund", "Beagle"}),
    frozenset({"Bulldog", "Boxer"}),
    frozenset({"German_Shepherd", "Rottweiler"}),
    frozenset({"Golden_Retriever", "Labrador_Retriever"}),
    frozenset({"Labrador_Retriever", "Golden_Retriever"}),
    frozenset({"Beagle", "Dachshund"}),
    frozenset({"Poodle", "Dachshund"}),
    frozenset({"Boxer", "Bulldog"}),
    frozenset({"Rottweiler", "German_Shepherd"}),
}


# ============================================================
# TAXONOMY CLASSIFIER
# ============================================================

def classify_failure(row, hard_classes=None):
    """
    Classify one failure into one of the nine taxonomy categories.

    Priority order:
        1. Similar Breed
        2. High Confidence
        3. Low Confidence
        4. Ambiguous
        5. Rare Class
        6. Background Confusion
        7. Pose / Occlusion
        8. Image Quality
        9. Other
    """

    if hard_classes is None:
        hard_classes = set()

    actual = str(row.get("actual_class", ""))
    predicted = str(row.get("predicted_class", ""))

    confidence = float(
        row.get("confidence", 0.0)
    )

    margin = float(
        row.get("margin", 1.0)
    )

    pair = frozenset({
        actual,
        predicted
    })

    # --------------------------------------------------------
    # 1. Similar Breed Error
    # --------------------------------------------------------

    if pair in SIMILAR_BREED_PAIRS:
        return "Similar Breed Error"

    # --------------------------------------------------------
    # 2. High Confidence Wrong Prediction
    # --------------------------------------------------------

    if confidence >= HIGH_CONF_THRESHOLD:
        return "High Confidence Wrong Prediction"

    # --------------------------------------------------------
    # 3. Low Confidence Error
    # --------------------------------------------------------

    if confidence < LOW_CONF_THRESHOLD:
        return "Low Confidence Error"

    # --------------------------------------------------------
    # 4. Ambiguous Image Error
    # --------------------------------------------------------

    if margin < AMBIGUOUS_MARGIN_THRESHOLD:
        return "Ambiguous Image Error"

    # --------------------------------------------------------
    # 5. Rare Class Error
    # --------------------------------------------------------

    if actual in hard_classes:
        return "Rare Class Error"

    # --------------------------------------------------------
    # 6. Background Confusion Error
    # --------------------------------------------------------

    if bool(row.get("background_confusion", False)):
        return "Background Confusion Error"

    # --------------------------------------------------------
    # 7. Pose / Occlusion Error
    # --------------------------------------------------------

    if bool(row.get("pose_occlusion", False)):
        return "Pose / Occlusion Error"

    # --------------------------------------------------------
    # 8. Image Quality Error
    # --------------------------------------------------------

    if bool(row.get("image_quality", False)):
        return "Image Quality Error"

    # --------------------------------------------------------
    # 9. Other Classification Error
    # --------------------------------------------------------

    return "Other Classification Error"


# ============================================================
# CONTROLLED TEST CASES
# ============================================================

def create_validation_cases():
    """
    Create controlled representative cases.

    These cases do NOT represent actual model predictions.
    They are used only to verify that each taxonomy rule
    can be triggered correctly.
    """

    cases = [

        # ----------------------------------------------------
        # 1. Similar Breed Error
        # ----------------------------------------------------

        {
            "case_id": 1,
            "expected_category": "Similar Breed Error",
            "actual_class": "Dachshund",
            "predicted_class": "Poodle",
            "confidence": 0.55,
            "margin": 0.25,
            "background_confusion": False,
            "pose_occlusion": False,
            "image_quality": False,
        },

        # ----------------------------------------------------
        # 2. High Confidence Wrong Prediction
        # ----------------------------------------------------

        {
            "case_id": 2,
            "expected_category":
                "High Confidence Wrong Prediction",
            "actual_class": "Beagle",
            "predicted_class": "Bulldog",
            "confidence": 0.92,
            "margin": 0.50,
            "background_confusion": False,
            "pose_occlusion": False,
            "image_quality": False,
        },

        # ----------------------------------------------------
        # 3. Low Confidence Error
        # ----------------------------------------------------

        {
            "case_id": 3,
            "expected_category":
                "Low Confidence Error",
            "actual_class": "Rottweiler",
            "predicted_class": "Poodle",
            "confidence": 0.30,
            "margin": 0.25,
            "background_confusion": False,
            "pose_occlusion": False,
            "image_quality": False,
        },

        # ----------------------------------------------------
        # 4. Ambiguous Image Error
        # ----------------------------------------------------

        {
            "case_id": 4,
            "expected_category":
                "Ambiguous Image Error",
            "actual_class": "Beagle",
            "predicted_class": "Bulldog",
            "confidence": 0.55,
            "margin": 0.05,
            "background_confusion": False,
            "pose_occlusion": False,
            "image_quality": False,
        },

        # ----------------------------------------------------
        # 5. Rare Class Error
        # ----------------------------------------------------

        {
            "case_id": 5,
            "expected_category":
                "Rare Class Error",
            "actual_class": "Rottweiler",
            "predicted_class": "Beagle",
            "confidence": 0.55,
            "margin": 0.30,
            "background_confusion": False,
            "pose_occlusion": False,
            "image_quality": False,
        },

        # ----------------------------------------------------
        # 6. Background Confusion Error
        # ----------------------------------------------------

        {
            "case_id": 6,
            "expected_category":
                "Background Confusion Error",
            "actual_class": "Beagle",
            "predicted_class": "Bulldog",
            "confidence": 0.55,
            "margin": 0.30,
            "background_confusion": True,
            "pose_occlusion": False,
            "image_quality": False,
        },

        # ----------------------------------------------------
        # 7. Pose / Occlusion Error
        # ----------------------------------------------------

        {
            "case_id": 7,
            "expected_category":
                "Pose / Occlusion Error",
            "actual_class": "German_Shepherd",
            "predicted_class": "Beagle",
            "confidence": 0.55,
            "margin": 0.30,
            "background_confusion": False,
            "pose_occlusion": True,
            "image_quality": False,
        },

        # ----------------------------------------------------
        # 8. Image Quality Error
        # ----------------------------------------------------

        {
            "case_id": 8,
            "expected_category":
                "Image Quality Error",
            "actual_class": "Poodle",
            "predicted_class": "Beagle",
            "confidence": 0.55,
            "margin": 0.30,
            "background_confusion": False,
            "pose_occlusion": False,
            "image_quality": True,
        },

        # ----------------------------------------------------
        # 9. Other Classification Error
        # ----------------------------------------------------

        {
            "case_id": 9,
            "expected_category":
                "Other Classification Error",
            "actual_class": "Beagle",
            "predicted_class": "Poodle",
            "confidence": 0.55,
            "margin": 0.30,
            "background_confusion": False,
            "pose_occlusion": False,
            "image_quality": False,
        },
    ]

    return cases


# ============================================================
# VALIDATION
# ============================================================

def validate_taxonomy():
    """
    Run all nine controlled taxonomy tests.
    """

    print("\n" + "=" * 70)
    print("DOG BREED ERROR TAXONOMY VALIDATION")
    print("=" * 70)

    cases = create_validation_cases()

    # Rottweiler is treated as a hard class ONLY for this
    # controlled validation example.
    hard_classes = {"Rottweiler"}

    results = []

    print("\n[INFO] Testing nine taxonomy categories...\n")

    for case in cases:

        predicted_category = classify_failure(
            case,
            hard_classes=hard_classes
        )

        expected_category = case["expected_category"]

        passed = (
            predicted_category == expected_category
        )

        results.append({
            "case_id": case["case_id"],
            "expected_category": expected_category,
            "predicted_category": predicted_category,
            "passed": passed,
        })

        status = "[PASS]" if passed else "[FAIL]"

        print(
            f"{status} Case {case['case_id']:02d}: "
            f"{expected_category}"
        )

        if not passed:
            print(
                f"       Expected : {expected_category}"
            )
            print(
                f"       Received : {predicted_category}"
            )

    return results


# ============================================================
# SAVE RESULTS
# ============================================================

def save_results(results):
    """
    Save validation results to JSON and TXT.
    """

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    total = len(results)

    passed = sum(
        1 for r in results
        if r["passed"]
    )

    failed = total - passed

    accuracy = (
        passed / total
        if total > 0
        else 0.0
    )

    category_results = {}

    for category in CATEGORY_NAMES:

        category_rows = [
            r for r in results
            if r["expected_category"] == category
        ]

        category_results[category] = {
            "tested": len(category_rows),
            "passed": sum(
                1 for r in category_rows
                if r["passed"]
            ),
            "failed": sum(
                1 for r in category_rows
                if not r["passed"]
            )
        }

    summary = {
        "experiment": "Dog Breed Nine-Category Taxonomy Validation",
        "dataset_note": (
            "Controlled validation of taxonomy logic. "
            "These cases are not additional test-set predictions."
        ),
        "number_of_categories": 9,
        "total_cases": total,
        "passed_cases": passed,
        "failed_cases": failed,
        "validation_accuracy": accuracy,
        "categories": category_results,
        "details": results
    }

    json_path = os.path.join(
        OUTPUT_DIR,
        "taxonomy_validation_summary.json"
    )

    with open(
        json_path,
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            summary,
            f,
            indent=2
        )

    txt_path = os.path.join(
        OUTPUT_DIR,
        "taxonomy_validation_report.txt"
    )

    with open(
        txt_path,
        "w",
        encoding="utf-8"
    ) as f:

        f.write(
            "DOG BREED ERROR TAXONOMY VALIDATION\n"
        )
        f.write("=" * 60 + "\n\n")

        f.write(
            "Purpose:\n"
        )

        f.write(
            "Validate the implementation of all nine "
            "dog-breed failure taxonomy categories.\n\n"
        )

        f.write(
            "IMPORTANT:\n"
        )

        f.write(
            "This is a controlled taxonomy validation test. "
            "It does not modify the actual 149-image test-set "
            "results.\n\n"
        )

        f.write(
            f"Total cases       : {total}\n"
        )

        f.write(
            f"Passed cases      : {passed}\n"
        )

        f.write(
            f"Failed cases      : {failed}\n"
        )

        f.write(
            f"Validation score  : "
            f"{accuracy:.4f} ({accuracy * 100:.2f}%)\n\n"
        )

        f.write(
            "CATEGORY RESULTS\n"
        )
        f.write("-" * 60 + "\n")

        for category in CATEGORY_NAMES:

            info = category_results[category]

            f.write(
                f"{category:40s} "
                f"Tested: {info['tested']}  "
                f"Passed: {info['passed']}  "
                f"Failed: {info['failed']}\n"
            )

        f.write("\n")
        f.write(
            "CASE DETAILS\n"
        )
        f.write("-" * 60 + "\n")

        for r in results:

            status = (
                "PASS"
                if r["passed"]
                else "FAIL"
            )

            f.write(
                f"Case {r['case_id']:02d} | "
                f"{status} | "
                f"Expected: "
                f"{r['expected_category']} | "
                f"Predicted: "
                f"{r['predicted_category']}\n"
            )

    print("\n" + "=" * 70)
    print("VALIDATION SUMMARY")
    print("=" * 70)

    print(f"Total categories tested : {total}")
    print(f"Passed                  : {passed}")
    print(f"Failed                  : {failed}")

    print(
        f"Validation accuracy     : "
        f"{accuracy:.4f} ({accuracy * 100:.2f}%)"
    )

    if failed == 0:
        print(
            "\n[PASS] ALL 9 TAXONOMY CATEGORIES "
            "ARE WORKING CORRECTLY."
        )
    else:
        print(
            "\n[WARNING] One or more taxonomy "
            "categories failed validation."
        )

    print(
        f"\n[SAVED] {json_path}"
    )

    print(
        f"[SAVED] {txt_path}"
    )

    return summary


# ============================================================
# MAIN
# ============================================================

def main():

    results = validate_taxonomy()

    save_results(results)


if __name__ == "__main__":
    main()