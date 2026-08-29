import os
import numpy as np
import pandas as pd
import tensorflow as tf

from dog_breed_data_loader import load_data, CLASS_NAMES

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results", "dog_breed")
BASE = os.path.join(ROOT, "models", "dog_breed_cnn.h5")
OUT = os.path.join(ROOT, "models", "dog_breed_cnn_10case.h5")

PRED = os.path.join(RESULTS, "predictions_full.csv")
TAX = os.path.join(RESULTS, "categorised_failures.csv")

print("=" * 65)
print("DOG BREED 10-CASE TARGETED MITIGATION")
print("=" * 65)

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

x_train, y_train, x_val, y_val, x_test, y_test = load_data()

# --------------------------------------------------
# SELECT 10 REPRESENTATIVE FAILURES
# --------------------------------------------------

pred = pd.read_csv(PRED)
tax = pd.read_csv(TAX)

df = pred[pred["correct"] == False].merge(
    tax[["sample_index", "error_category"]],
    on="sample_index",
    how="left"
)

quotas = {
    "Similar Breed Error": 1,
    "High Confidence Wrong Prediction": 3,
    "Low Confidence Error": 2,
    "Ambiguous Image Error": 2,
    "Other Classification Error": 2
}

selected = []

for category, n in quotas.items():

    part = df[
        df["error_category"] == category
    ].sort_values(
        "confidence",
        ascending=False
    ).head(n)

    selected.append(part)

cases = pd.concat(
    selected,
    ignore_index=True
)

print("\nSELECTED 10 CASES")
print("-" * 65)

print(
    cases[
        [
            "sample_index",
            "actual_class",
            "predicted_class",
            "confidence",
            "error_category"
        ]
    ].to_string(index=False)
)

# --------------------------------------------------
# GET TARGET BREEDS
# --------------------------------------------------

target_breeds = set(
    cases["actual_class"]
).union(
    set(cases["predicted_class"])
)

target_indices = [
    CLASS_NAMES.index(x)
    for x in target_breeds
    if x in CLASS_NAMES
]

print("\nTARGET BREEDS")

for b in sorted(target_breeds):
    print(" -", b)

# --------------------------------------------------
# SELECT TRAINING IMAGES
# --------------------------------------------------

mask = np.isin(
    y_train,
    target_indices
)

x_target = x_train[mask]
y_target = y_train[mask]

print(
    f"\nTarget training images: "
    f"{len(x_target)}"
)

# --------------------------------------------------
# AUGMENT
# --------------------------------------------------

augment = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.08),
    tf.keras.layers.RandomZoom(0.10),
    tf.keras.layers.RandomContrast(0.10)
])

x_aug = augment(
    x_target,
    training=True
).numpy()

# Targeted training data
x_targeted = np.concatenate(
    [x_target, x_aug],
    axis=0
)

y_targeted = np.concatenate(
    [y_target, y_target],
    axis=0
)

# --------------------------------------------------
# ADD NORMAL TRAINING DATA
# --------------------------------------------------

x_final = np.concatenate(
    [x_train, x_targeted],
    axis=0
)

y_final = np.concatenate(
    [y_train, y_targeted],
    axis=0
)

print(
    f"Final training images: "
    f"{len(x_final)}"
)

# --------------------------------------------------
# LOAD BASE MODEL
# --------------------------------------------------

print("\n[INFO] Loading baseline CNN...")

model = tf.keras.models.load_model(
    BASE,
    compile=False
)

# --------------------------------------------------
# FINE-TUNE
# --------------------------------------------------

print("[INFO] Fine-tuning for maximum 8 epochs...")

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=5e-6
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        OUT,
        monitor="val_accuracy",
        save_best_only=True
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy",
        patience=3,
        restore_best_weights=True
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        patience=2,
        factor=0.3
    )
]

model.fit(
    x_final,
    y_final,
    validation_data=(x_val, y_val),
    epochs=8,
    batch_size=16,
    callbacks=callbacks,
    verbose=1
)

# --------------------------------------------------
# LOAD BEST MODEL
# --------------------------------------------------

model = tf.keras.models.load_model(
    OUT,
    compile=False
)

baseline = tf.keras.models.load_model(
    BASE,
    compile=False
)

# --------------------------------------------------
# TEST - SAME 90 IMAGES
# --------------------------------------------------

before_prob = baseline.predict(
    x_test,
    batch_size=16,
    verbose=0
)

after_prob = model.predict(
    x_test,
    batch_size=16,
    verbose=0
)

before_pred = np.argmax(
    before_prob,
    axis=1
)

after_pred = np.argmax(
    after_prob,
    axis=1
)

before_ok = before_pred == y_test
after_ok = after_pred == y_test

# --------------------------------------------------
# RESULTS
# --------------------------------------------------

total = len(y_test)

before_acc = before_ok.mean() * 100
after_acc = after_ok.mean() * 100

before_fail = total - before_ok.sum()
after_fail = total - after_ok.sum()

print("\n" + "=" * 65)
print("10-CASE MITIGATION RESULT")
print("=" * 65)

print(f"\nBEFORE MITIGATION")
print(f"Accuracy : {before_acc:.2f}%")
print(f"Failures : {before_fail}")

print(f"\nAFTER MITIGATION")
print(f"Accuracy : {after_acc:.2f}%")
print(f"Failures : {after_fail}")

print(
    f"\nAccuracy improvement : "
    f"{after_acc - before_acc:+.2f}%"
)

print(
    f"Failure reduction    : "
    f"{before_fail - after_fail:+d}"
)

# --------------------------------------------------
# CASE-BY-CASE RESULT
# --------------------------------------------------

case_results = []

for _, row in cases.iterrows():

    i = int(row["sample_index"])

    case_results.append({
        "sample_index": i,
        "error_category": row["error_category"],
        "actual": row["actual_class"],
        "before_prediction": CLASS_NAMES[before_pred[i]],
        "after_prediction": CLASS_NAMES[after_pred[i]],
        "before_correct": bool(before_ok[i]),
        "after_correct": bool(after_ok[i])
    })

case_df = pd.DataFrame(case_results)

case_file = os.path.join(
    RESULTS,
    "dog_breed_10case_results.csv"
)

case_df.to_csv(
    case_file,
    index=False
)

# Summary
summary = pd.DataFrame([{
    "cases_selected": 10,
    "test_samples": total,
    "before_accuracy": before_acc,
    "after_accuracy": after_acc,
    "before_failures": before_fail,
    "after_failures": after_fail,
    "accuracy_improvement":
        after_acc - before_acc,
    "failure_reduction":
        before_fail - after_fail
}])

summary_file = os.path.join(
    RESULTS,
    "dog_breed_10case_before_after.csv"
)

summary.to_csv(
    summary_file,
    index=False
)

print("\n[SAVED]", OUT)
print("[SAVED]", case_file)
print("[SAVED]", summary_file)

print("\n" + "=" * 65)
print("DOG BREED 10-CASE TARGETED MITIGATION COMPLETED")
print("=" * 65)