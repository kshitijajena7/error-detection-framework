import os
import csv
import numpy as np
import tensorflow as tf
from dog_breed_data_loader import load_data, CLASS_NAMES

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.path.join(ROOT, "models", "dog_breed_cnn.h5")
OUT = os.path.join(ROOT, "results", "dog_failure_report.csv")

_, _, _, _, x_test, y_test = load_data()
model = tf.keras.models.load_model(MODEL)

probs = model.predict(x_test, verbose=0)
preds = np.argmax(probs, axis=1)
conf = np.max(probs, axis=1)

rows = []

for i, (actual, pred) in enumerate(zip(y_test, preds)):
    if actual != pred:
        rows.append([
            i,
            CLASS_NAMES[actual],
            CLASS_NAMES[pred],
            round(float(conf[i]) * 100, 2)
        ])

with open(OUT, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "Test_Index",
        "Actual",
        "Predicted",
        "Confidence_Percent"
    ])
    writer.writerows(rows)

print("\n========== FAILURE REPORT ==========")
print("Test images:", len(y_test))
print("Correct:", np.sum(preds == y_test))
print("Failures:", np.sum(preds != y_test))
print(f"Accuracy: {np.mean(preds == y_test)*100:.2f}%")
print("Report:", OUT)

print("\nFirst 10 failures:")
for row in rows[:10]:
    print(row)
    