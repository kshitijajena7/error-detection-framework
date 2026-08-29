import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np

classes = [
    "Alaskan Malamute",
    "Doberman",
    "German Shepherd",
    "Golden Retriever",
    "Labrador Retriever",
    "Siberian Husky"
]

train = [70] * 6
validation = [15] * 6
test = [15] * 6

x = np.arange(len(classes))
width = 0.25

plt.figure(figsize=(12, 6))

plt.bar(x - width, train, width, label="Train")
plt.bar(x, validation, width, label="Validation")
plt.bar(x + width, test, width, label="Test")

plt.xlabel("Dog Breed")
plt.ylabel("Number of Images")
plt.title("Dog Breed Dataset Class Distribution")

plt.xticks(x, classes, rotation=25, ha="right")
plt.legend()

plt.tight_layout()

output_dir = Path("results/figures")
output_dir.mkdir(parents=True, exist_ok=True)

output_file = output_dir / "dog_breed_class_distribution.png"

plt.savefig(output_file, dpi=300, bbox_inches="tight")
plt.show()

print(f"Graph saved to: {output_file}")