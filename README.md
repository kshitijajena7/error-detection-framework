# Failure Analysis and Explainability Framework for Deep Learning Models and Machine Learning Models

A lightweight, dataset-independent framework that attaches to any TensorFlow/Keras image
classification model as a single Keras callback. It monitors **training-time failures**
(gradient instability, loss divergence, numerical overflow, configuration issues) while a
model trains, and provides a separate **post-training misclassification analysis** pipeline
(taxonomy, Grad-CAM, SHAP, and mitigation recommendations) to explain individual wrong
predictions once training is done.

The two halves of the framework are intentionally kept separate: one answers *"did the
optimisation process behave abnormally?"*, the other answers *"why did a trained, converged
model get this specific prediction wrong?"*.

---

## Results at a Glance

| Dataset | Test Samples | Accuracy | Failures |
|---|---:|---:|---:|
| CIFAR-10 | 10,000 | 84.18% | 1,582 |
| Dog-Breed | 149 | 97.99% | 3 |

| Analysis | Dog-Breed Coverage |
|---|---:|
| Failure Taxonomy | 3/3 |
| Grad-CAM | 3/3 |
| SHAP | 3/3 |
| Recommendations | 3/3 |

---

## Why this project exists

Most deep learning projects declare success when a model crosses some accuracy threshold on
a held-out test set. This project treats a model's errors as at least as informative as its
correct predictions, and builds tooling around understanding *why* those errors happen rather
than just measuring how often they do.

---

## Architecture

### 1. Training-time failure monitoring

A single Keras callback (`FailureDetectorCallback`) wraps seven dataset-independent modules
that run after every training epoch, with no hardcoded references to any specific dataset,
class count, or expected accuracy range:

| Module | File | Responsibility |
|---|---|---|
| CNN Model | `model.py` | Baseline three-block CNN architecture |
| Gradient Monitor | `gradient_monitor.py` | Detects exploding/vanishing gradients |
| Loss Monitor | `loss_monitor.py` | Detects loss divergence, NaN/Inf, oscillation |
| Numerical Monitor | `numerical_monitor.py` | Detects weight numerical instability |
| Hyperparameter Checker | `hyperparameter_checker.py` | Flags risky hyperparameter configurations |
| Device Checker | `device_checker.py` | Verifies GPU/CPU device consistency |
| Failure Detector Callback | `failure_detector.py` | Orchestrates all monitors each epoch |
| Failure Logger | `failure_logger.py` | Writes structured CSV / per-epoch JSON reports |

Failures are grouped into **nine training-failure categories**. All nine were correctly
detected in controlled injection tests (9/9), and monitoring overhead measured under 5% of
total training time.

### 2. Post-training explainability and misclassification analysis

Once a model is trained, a separate pipeline explains its *wrong* predictions:

- **Grad-CAM** (`gradcam.py`) — spatial heatmaps showing which image regions drove a prediction
- **SHAP** (`shap_explainer.py`) — GradientExplainer-based per-pixel attribution
- **Misclassification taxonomy** — every wrong test prediction is assigned to one failure
  category based on predicted class, confidence, and top-2 margin
- **Recommendation engine** — maps each failure category to a concrete mitigation strategy

Both Grad-CAM and SHAP are dataset-independent: pointing them at a new model only requires
swapping the model checkpoint, class-name list, and test images.

---

## Datasets and verified results

### CIFAR-10 (primary benchmark)

- 60,000 images, 10 classes (50,000 train / 10,000 test)
- **Test accuracy: 84.18%** (8,418 / 10,000 correct)
- 1,582 misclassified images, categorised with a **six-category** misclassification taxonomy:

| Failure Category | Count | Percentage |
|---|---:|---:|
| High Confidence Wrong Prediction | 543 | 34.32% |
| Similar Object Error | 538 | 34.01% |
| Rare Class Error | 173 | 10.94% |
| Ambiguous Image Error | 131 | 8.28% |
| Background Confusion Error | 129 | 8.15% |
| Low Confidence Error | 68 | 4.30% |

- Mean prediction confidence: 0.9423 (correct) vs. 0.7209 (incorrect)
- Weakest classes: cat (F1 0.6999), dog (F1 0.7660) — consistent with published CIFAR-10 results

### Dog-Breed extension (independent addition)

- 967 images, 10 breeds (675 train / 143 validation / 149 test)
- **Test accuracy: 97.99%** (146 / 149 correct, only 3 misclassified)
- Extended to a **nine-category** misclassification taxonomy (adds Pose/Occlusion Error, Image
  Quality Error, and Other Classification Error), validated **9/9 (100%)** on synthetic test cases
- All 3 real-world failures explained individually with **Grad-CAM (3/3)** and **SHAP (3/3)**,
  and all 3 mapped to a recommendation by the recommendation engine (3/3)
- All 3 failures were classified as **Low Confidence Error** (confidence 0.3535, 0.3535, and
  0.2917). This indicates a consistent pattern of model uncertainty, although the small
  number of observed failures is insufficient to establish a definitive common root cause

No results in this README are estimated or extrapolated — every figure above comes directly
from the verified evaluation artifacts (`classification_report.txt`, `evaluation_metrics.json`,
`final_results_report.txt`, and the corresponding dog-breed reports).

---

## Reproducing the dog-breed pipeline

```bash
python src/dog_breed_failure_collector.py
python src/dog_breed_error_taxonomy.py
python src/dog_breed_taxonomy_validation.py
python src/dog_breed_gradcam.py
python src/dog_breed_shap.py
python src/dog_breed_recommendation_engine.py
python src/dog_breed_final_results_consolidation.py
```

---

## Project structure

```
.
├── src/
│   ├── model.py                    # CNN architecture
│   ├── gradient_monitor.py         # Training-failure module
│   ├── loss_monitor.py             # Training-failure module
│   ├── numerical_monitor.py        # Training-failure module
│   ├── hyperparameter_checker.py   # Training-failure module
│   ├── device_checker.py           # Training-failure module
│   ├── failure_detector.py         # Callback orchestrator
│   ├── failure_logger.py           # CSV / JSON report writer
│   ├── gradcam.py                  # Post-training explainability
│   ├── shap_explainer.py           # Post-training explainability
│   └── dog_breed_*.py              # Dog-breed extension pipeline
├── results/                        # CIFAR-10 evaluation artifacts and figures
├── results/dog_breed/              # Dog-breed evaluation artifacts and figures
└── README.md
```

---

## Key design property

The framework contains **no hardcoded references to any specific dataset**. Class names,
expected image dimensions, and accuracy ranges are all passed in as runtime parameters, not
embedded in any module. The same framework architecture was reused for the dog-breed extension, with dataset loading
and class-name configuration adapted for the new dataset.

---

