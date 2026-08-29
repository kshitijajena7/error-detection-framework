import os
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILE = os.path.join(ROOT, "results", "dog_failure_report.csv")

df = pd.read_csv(FILE)

print("\n========== FAILURE CASE SELECTION ==========")

# Highest-confidence wrong predictions
print("\n1. TOP HIGH-CONFIDENCE FAILURES")
print(
    df.sort_values("Confidence_Percent", ascending=False)
      .head(10)
      .to_string(index=False)
)

# Breed-pair confusion counts
print("\n2. BREED CONFUSION PAIRS")
pairs = (
    df.groupby(["Actual", "Predicted"])
      .size()
      .reset_index(name="Failures")
      .sort_values("Failures", ascending=False)
)

print(pairs.to_string(index=False))

# Golden ↔ Labrador
print("\n3. GOLDEN ↔ LABRADOR")
gl = df[
    ((df["Actual"] == "Golden_Retriever") &
     (df["Predicted"] == "Labrador_Retriever")) |
    ((df["Actual"] == "Labrador_Retriever") &
     (df["Predicted"] == "Golden_Retriever"))
].sort_values("Confidence_Percent", ascending=False)

print(gl.to_string(index=False))

# Malamute ↔ Husky
print("\n4. MALAMUTE ↔ HUSKY")
mh = df[
    ((df["Actual"] == "Alaskan_Malamute") &
     (df["Predicted"] == "Siberian_Husky")) |
    ((df["Actual"] == "Siberian_Husky") &
     (df["Predicted"] == "Alaskan_Malamute"))
].sort_values("Confidence_Percent", ascending=False)

print(mh.to_string(index=False))

print("\n============================================")