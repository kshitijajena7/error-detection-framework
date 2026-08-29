# Failure Analysis and Explainability Framework for Deep Learning Models

## Overview

This project implements a **failure analysis, explainability, and mitigation framework for deep-learning image classification**.

The core workflow is:

**Prediction → Failure Detection → Error Categorisation → Explanation → Mitigation → Re-evaluation → Verification**

The project was first evaluated on **CIFAR-10** and was then extended to a focused **six-class dog-breed experiment** involving visually similar breeds.

---

## Objectives

- Detect incorrect model predictions.
- Record actual class, predicted class, confidence, and status.
- Categorise model failures.
- Explain failures using **Grad-CAM** and **SHAP**.
- Investigate visually similar-class confusion.
- Recommend and apply mitigation strategies.
- Re-evaluate the **same test images** after mitigation.
- Verify whether failures changed from **WRONG → CORRECT**.
- Generate case-level evidence for evaluation and viva demonstration.

---

# 1. Framework Workflow

```text
Test Image
    |
    v
Baseline CNN
    |
    v
Failure Detection
    |
    v
Error Taxonomy
    |
    +------------------+
    |                  |
    v                  v
Grad-CAM             SHAP
    |                  |
    +--------+---------+
             |
             v
Mitigation Recommendation
             |
             v
Mitigation Model
             |
             v
Same Test Image Re-evaluated
             |
             v
Before -> After Comparison
             |
             v
Verified Outcome
```

---

# 2. CIFAR-10 Experiment

CIFAR-10 was used as the initial framework-validation dataset.

- 60,000 colour images
- 10 classes
- 32 × 32 resolution
- 50,000 training images
- 10,000 test images

The CIFAR-10 experiment established the baseline framework for:

- CNN classification
- Evaluation
- Failure collection
- Confidence analysis
- Failure categorisation
- Grad-CAM
- SHAP
- Failure reporting

The submitted project report recorded **84.18% test accuracy** and **1,582 misclassified test samples** for this experiment.

---

# 3. Current Dog-Breed Experiment

The current experiment focuses on **fine-grained classification and visually similar breed confusion**.

### Classes

1. Alaskan Malamute
2. Doberman
3. German Shepherd
4. Golden Retriever
5. Labrador Retriever
6. Siberian Husky

### Dataset

| Split | Images |
|---|---:|
| Training | 420 |
| Validation | 90 |
| Test | 90 |
| **Total** | **600** |

Each class contains:

- 70 training images
- 15 validation images
- 15 test images

The project uses a fixed split with random seed **42**.

---

# 4. Baseline CNN

The baseline CNN provides the original prediction against which mitigation is evaluated.

For each test image, the framework records:

- Sample index
- Actual breed
- Predicted breed
- Confidence
- Correct/incorrect status

Incorrect predictions are passed to the failure-analysis pipeline.

---

# 5. Failure Analysis

The project treats model errors as structured failure events rather than simply counting incorrect predictions.

The analysis includes:

- Similar-breed confusion
- High-confidence incorrect predictions
- Low-confidence predictions
- Ambiguous visual content
- Background-related confusion
- Class-specific weaknesses

Failure information is stored in structured CSV/JSON result files.

---

# 6. Explainability

## Grad-CAM

**Grad-CAM (Gradient-weighted Class Activation Mapping)** is used to show which image regions influenced a model prediction.

It helps investigate whether the model focused on:

- The dog itself
- Face/head features
- Body features
- Background regions
- Other potentially misleading visual features

**Grad-CAM is an explainability method, not a mitigation algorithm.**

## SHAP

**SHAP (SHapley Additive exPlanations)** provides feature-contribution information for model predictions.

It is used together with Grad-CAM to provide complementary evidence about why a prediction was made.

**SHAP is an explainability method, not a mitigation algorithm.**

---

# 7. Mitigation Methods

The project evaluates transfer-learning based mitigation approaches.

## MobileNetV2

MobileNetV2 uses ImageNet-pretrained features followed by dog-breed classification.

The workflow includes:

1. Load ImageNet-pretrained features.
2. Train the classification head.
3. Fine-tune selected later layers.
4. Re-evaluate the same test images.
5. Compare predictions with the baseline.

## EfficientNetB0

EfficientNetB0 was also evaluated as an alternative transfer-learning architecture.

The recorded experiment achieved:

- **Test accuracy: 78.89%**
- **Test failures: 19**

The final dissertation should compare experimentally supported mitigation methods rather than claiming a method is best without evidence.

---


# 7A. Mitigation Experiments and Iterative Development

The mitigation stage was developed through **multiple experimental attempts** rather than selecting a model without comparison.

The project contains three main mitigation directions that should be described as an iterative experimental process:

### Attempt 1 — Targeted / Intervention-Based Mitigation

A targeted mitigation approach was developed for specific failure cases and visually similar breed confusions.

The purpose was to investigate whether correcting the model's weaknesses at the failure/case level could improve predictions.

Relevant implementation includes:

```text
dog_breed_cnn_targeted.h5
dog_breed_intervention.py
dog_breed_select_cases.py
dog_breed_targeted_pairs.py
```

### Attempt 2 — Transfer Learning / MobileNetV2

The next approach used **MobileNetV2 transfer learning** with ImageNet-pretrained features.

The process included:

- Pretrained feature extraction
- Classification-head training
- Fine-tuning
- Re-evaluation of the same test images
- Comparison of baseline and post-mitigation predictions

This approach produced the current case-level mitigation evidence, including **48 verified WRONG → CORRECT cases**.

### Attempt 3 — EfficientNetB0

EfficientNetB0 was then evaluated as another pretrained transfer-learning architecture.

The recorded experiment achieved:

- **78.89% test accuracy**
- **19 test failures**

The final dissertation should present these approaches as an **experimental comparison**, rather than claiming that a particular method was selected before the experiments were performed.

The final selected mitigation method should be identified using the actual saved metrics and prediction-change results.

---

# 7B. Failure / Error Evidence

The project records failures at both the **dataset/model level** and the **individual case level**.

For each failure, the analysis can include:

- Sample index
- Actual breed
- Incorrect predicted breed
- Prediction confidence
- Failure category
- Grad-CAM explanation
- SHAP explanation
- Recommended mitigation
- Before-mitigation prediction
- After-mitigation prediction
- Final verification status

For the current 90-image dog-breed test set, the saved prediction comparison contains:

| Outcome | Cases |
|---|---:|
| WRONG → CORRECT | **48** |
| CORRECT → WRONG | 2 |
| WRONG → WRONG | 10 |
| CORRECT → CORRECT | 30 |

The most important failure-handling result is therefore:

**48 real baseline failures were converted to correct predictions after mitigation.**

The project does not manually change a prediction to obtain this result. A case is classified as handled only when the post-mitigation predicted class matches the true label.

---

# 7C. Image-Based Proof

The project also generates **case-level image evidence** instead of relying only on numerical tables.

The current handled-case evidence is stored in:

```text
results/dog_breed/viva_handled_48/
```

Important contents include:

```text
verified_handled_cases.csv
case_*.png
```

Each case-level frame combines the available evidence into a single view:

1. Original test image
2. Actual breed
3. Real wrong-predicted-breed reference image
4. Existing Grad-CAM result
5. Existing SHAP result
6. Error identification
7. Mitigation algorithm
8. Real before → after comparison
9. Same test image after mitigation
10. Correct post-mitigation prediction
11. Final handled status

The image evidence is linked to the saved prediction results.

**No prediction is manually assigned.**

**No new Grad-CAM or SHAP result is fabricated for the proof frames.**

This provides visual evidence for the complete:

**Error → Explanation → Mitigation → Correction**

workflow.

---

# 7D. Example Case-Level Result

A typical handled case is represented as:

```text
ACTUAL:
Labrador Retriever

BEFORE:
Golden Retriever (73.53%)
WRONG

MITIGATION:
MobileNetV2 Transfer Learning

AFTER:
Labrador Retriever (99.90%)
CORRECT

REAL CHANGE:
WRONG → CORRECT
```

The important principle is that the **same test image** is used before and after mitigation.

The final result is verified against the dataset's true label.

---

# 8. Real Before → After Verification

The current experiment evaluates mitigation using the **same test images**.

The verified prediction-change analysis contains:

| Prediction Change | Cases |
|---|---:|
| **WRONG → CORRECT** | **48** |
| CORRECT → WRONG | 2 |
| WRONG → WRONG | 10 |
| CORRECT → CORRECT | 30 |
| **Total** | **90** |

The **48 WRONG → CORRECT cases** are the verified handled cases used for the current case-level mitigation evidence.

A case is considered corrected when:

```text
after_predicted_class == actual_class
```

No prediction is manually assigned.

---

# 9. Case-Level Evidence

The current handled-case evidence contains:

1. Original test image
2. Actual breed
3. Real wrong-predicted-breed reference
4. Existing Grad-CAM
5. Existing SHAP
6. Error identification
7. Mitigation algorithm
8. Real before → after comparison
9. Same test image after mitigation
10. Correct prediction and confidence
11. Handled status

The evidence uses existing model outputs and saved results.

**No new Grad-CAM or SHAP result is fabricated for the proof frames.**

---

# 10. Viva Demonstration

The interactive demonstration is implemented in:

```text
src/dog_breed_demo.py
```

The viva flow is:

```text
Baseline Prediction
       ↓
Failure Detected
       ↓
Actual Breed Identified
       ↓
Grad-CAM + SHAP
       ↓
Mitigation
       ↓
Same Image Re-evaluated
       ↓
Before → After
       ↓
WRONG → CORRECT
       ↓
Evidence Popup
```

The demo provides organised access to failure cases and verified handled-case evidence.

---

# 11. Main Source Files

| File | Purpose |
|---|---|
| `dog_breed_data_loader.py` | Dataset loading and preprocessing |
| `dog_breed_model.py` | Baseline dog-breed CNN |
| `dog_breed_evaluate.py` | Evaluation |
| `dog_breed_error_taxonomy.py` | Failure categorisation |
| `dog_breed_failure_collector.py` | Failure collection |
| `dog_breed_gradcam.py` | Grad-CAM |
| `dog_breed_shap.py` | SHAP |
| `dog_breed_recommendation_engine.py` | Mitigation recommendations |
| `dog_breed_transfer_learning.py` | Transfer learning |
| `dog_breed_mitigation_finetune.py` | Fine-tuning mitigation |
| `dog_breed_efficientnet.py` | EfficientNetB0 experiment |
| `dog_breed_intervention.py` | Intervention workflow |
| `dog_breed_fixed_cases_proof.py` | Handled-case evidence |
| `create_viva_handled_48.py` | Generates 48-case evidence |
| `dog_breed_demo.py` | Interactive viva demonstration |

---

# 12. Important Results

Current dog-breed evidence is stored under:

```text
results/dog_breed/
```

The main handled-case evidence is:

```text
results/dog_breed/viva_handled_48/
```

Important files include:

```text
verified_handled_cases.csv
case_*.png
```

The CSV contains the verified before/after prediction information.

---

# 13. Evidence and Reproducibility Rules

The project distinguishes between:

### Model result
A prediction produced by a trained/saved model.

### Explanation
Grad-CAM or SHAP output describing model behaviour.

### Recommendation
A proposed mitigation generated by the analysis/recommendation stage.

### Verified mitigation result
A post-mitigation prediction compared against the true label.

A result is reported as **WRONG → CORRECT** only when the post-mitigation predicted class matches the true class.

---

# 14. Current Project Status

- CIFAR-10 framework validation: **Completed**
- Six-class dog dataset: **Completed**
- Baseline dog-breed model: **Completed**
- Failure collection: **Completed**
- Failure taxonomy: **Implemented**
- Grad-CAM: **Implemented**
- SHAP: **Implemented**
- Multiple mitigation attempts/approaches: **Completed**
- Targeted/intervention-based mitigation: **Implemented/Evaluated**
- MobileNetV2 transfer-learning mitigation: **Implemented**
- EfficientNetB0 transfer-learning experiment: **Completed**
- Mitigation comparison: **Completed**
- Before/after analysis: **Completed**
- 48 verified WRONG → CORRECT cases: **Completed**
- Case-level image proof with Grad-CAM + SHAP evidence: **Completed**
- Interactive viva demonstration: **Completed**
- Interactive viva demonstration: **Completed**

---

# 15. Final Contribution

The project demonstrates an integrated approach to model failure analysis:

**Failure Detection + Error Analysis + Explainability + Mitigation + Verification**

The important distinction is that the framework does not stop after identifying a wrong prediction.

It attempts to:

1. Find the failure.
2. Categorise the failure.
3. Explain the model behaviour.
4. Recommend/apply mitigation.
5. Re-test the same image.
6. Verify whether the failure was actually handled.

The current dog-breed experiment provides **48 verified WRONG → CORRECT prediction changes** as case-level evidence of mitigation.

---

## Project Status

**Current implementation is prepared for dissertation reporting and live viva demonstration.**
