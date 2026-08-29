import os
import numpy as np
import pandas as pd
import tensorflow as tf

from dog_breed_data_loader import load_data, CLASS_NAMES

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results", "dog_breed")

PRED_FILE = os.path.join(
    RESULTS, "predictions_full.csv"
)

BASE_MODEL = os.path.join(
    ROOT, "models", "dog_breed_cnn.h5"
)

OUT_MODEL = os.path.join(
    ROOT, "models", "dog_breed_cnn_targeted.h5"
)

PAIR_FILE = os.path.join(
    RESULTS, "targeted_confusion_pairs.csv"
)

BEFORE_AFTER = os.path.join(
    RESULTS, "targeted_pair_before_after.csv"
)

print("=" * 65)
print("DOG BREED TARGETED CONFUSION-PAIR MITIGATION")
print("=" * 65)

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

x_train, y_train, x_val, y_val, x_test, y_test = load_data()

df = pd.read_csv(PRED_FILE)

failures = df[
    df["correct"] == False
].copy()

print(f"\nFailures analysed: {len(failures)}")

# --------------------------------------------------
# FIND CONFUSION PAIRS
# --------------------------------------------------

failures["pair"] = failures.apply(
    lambda r: " <-> ".join(
        sorted([
            str(r["actual_class"]),
            str(r["predicted_class"])
        ])
    ),
    axis=1
)

pairs = (
    failures
    .groupby("pair")
    .size()
    .reset_index(name="failure_count")
    .sort_values(
        "failure_count",
        ascending=False
    )
)

pairs["percentage"] = (
    pairs["failure_count"]
    / len(failures)
    * 100
)

print("\n" + "-" * 65)
print("ACTUAL CONFUSION-PAIR FREQUENCY")
print("-" * 65)

print(
    pairs.to_string(index=False)
)

pairs.to_csv(
    PAIR_FILE,
    index=False
)

print(f"\n[SAVED] {PAIR_FILE}")

# --------------------------------------------------
# SELECT TOP PAIRS
# --------------------------------------------------

top_pairs = pairs.head(5)

print("\n" + "-" * 65)
print("TOP TARGETED PAIRS")
print("-" * 65)

for _, row in top_pairs.iterrows():
    print(
        f"{row['pair']} : "
        f"{int(row['failure_count'])} failures "
        f"({row['percentage']:.2f}%)"
    )

# --------------------------------------------------
# GET TARGET BREEDS
# --------------------------------------------------

target_breeds = set()

for pair in top_pairs["pair"]:
    for breed in pair.split(" <-> "):
        target_breeds.add(breed)

target_indices = [
    CLASS_NAMES.index(b)
    for b in target_breeds
    if b in CLASS_NAMES
]

print("\nTarget breeds:")

for breed in sorted(target_breeds):
    print(" -", breed)

# --------------------------------------------------
# TARGET TRAINING DATA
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
# AUGMENT TARGET DATA
# --------------------------------------------------

augment = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.10),
    tf.keras.layers.RandomZoom(0.12),
    tf.keras.layers.RandomContrast(0.12),
    tf.keras.layers.RandomTranslation(
        0.08, 0.08
    )
])

x_aug = augment(
    x_target,
    training=True
).numpy()

# Repeat targeted examples
x_targeted = np.concatenate(
    [
        x_target,
        x_aug,
        x_aug
    ],
    axis=0
)

y_targeted = np.concatenate(
    [
        y_target,
        y_target,
        y_target
    ],
    axis=0
)

# --------------------------------------------------
# COMBINE WITH ORIGINAL TRAINING DATA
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

print("\n[INFO] Loading baseline model...")

model = tf.keras.models.load_model(
    BASE_MODEL,
    compile=False
)

# --------------------------------------------------
# FINE-TUNE
# --------------------------------------------------

print("[INFO] Targeted fine-tuning...")

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=1e-5
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        OUT_MODEL,
        monitor="val_accuracy",
        save_best_only=True
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy",
        patience=4,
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
    epochs=12,
    batch_size=16,
    callbacks=callbacks,
    verbose=1
)

# --------------------------------------------------
# BEFORE / AFTER
# --------------------------------------------------

baseline = tf.keras.models.load_model(
    BASE_MODEL,
    compile=False
)

mitigated = tf.keras.models.load_model(
    OUT_MODEL,
    compile=False
)

before_prob = baseline.predict(
    x_test,
    verbose=0
)

after_prob = mitigated.predict(
    x_test,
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

before_correct = (
    before_pred == y_test
)

after_correct = (
    after_pred == y_test
)

total = len(y_test)

before_acc = (
    before_correct.mean() * 100
)

after_acc = (
    after_correct.mean() * 100
)

before_failures = (
    total - before_correct.sum()
)

after_failures = (
    total - after_correct.sum()
)

# --------------------------------------------------
# PRINT RESULTS
# --------------------------------------------------

print("\n" + "=" * 65)
print("TARGETED MITIGATION RESULT")
print("=" * 65)

print("\nBEFORE MITIGATION")
print(f"Accuracy : {before_acc:.2f}%")
print(f"Failures : {before_failures}")

print("\nAFTER MITIGATION")
print(f"Accuracy : {after_acc:.2f}%")
print(f"Failures : {after_failures}")

print(
    f"\nAccuracy improvement : "
    f"{after_acc - before_acc:+.2f}%"
)

print(
    f"Failure reduction    : "
    f"{before_failures - after_failures:+d}"
)

# --------------------------------------------------
# SAVE
# --------------------------------------------------

result = pd.DataFrame([{
    "test_samples": total,
    "before_accuracy": before_acc,
    "after_accuracy": after_acc,
    "before_failures": before_failures,
    "after_failures": after_failures,
    "accuracy_improvement":
        after_acc - before_acc,
    "failure_reduction":
        before_failures - after_failures
}])

result.to_csv(
    BEFORE_AFTER,
    index=False
)

print(f"\n[SAVED] {OUT_MODEL}")
print(f"[SAVED] {BEFORE_AFTER}")

print("\n" + "=" * 65)
print("TARGETED CONFUSION-PAIR MITIGATION COMPLETED")
print("=" * 65)