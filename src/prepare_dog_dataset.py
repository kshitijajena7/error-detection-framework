"""
prepare_dog_dataset.py

Creates a train/validation/test split for the 10-breed
dog classification dataset.

Original dataset is NOT modified.
Existing CIFAR-10 data is NOT modified.
"""

import os
import shutil
import random

# ---------------------------------------------------------
# PATHS
# ---------------------------------------------------------

SOURCE_DIR = r"C:\Users\kshit\Downloads\archive (1)\dataset"

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

OUTPUT_DIR = os.path.join(
    PROJECT_ROOT,
    "data",
    "dog_breeds"
)

# ---------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------

RANDOM_SEED = 42

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
}

random.seed(RANDOM_SEED)


# ---------------------------------------------------------
# CHECK SOURCE
# ---------------------------------------------------------

if not os.path.exists(SOURCE_DIR):
    raise FileNotFoundError(
        f"Dataset not found:\n{SOURCE_DIR}"
    )


# ---------------------------------------------------------
# GET BREEDS
# ---------------------------------------------------------

breeds = sorted([
    name
    for name in os.listdir(SOURCE_DIR)
    if os.path.isdir(os.path.join(SOURCE_DIR, name))
])

if len(breeds) == 0:
    raise RuntimeError(
        "No breed folders found in the dataset."
    )

print("=" * 70)
print("DOG BREED DATASET PREPARATION")
print("=" * 70)

print(f"\n[INFO] Source : {SOURCE_DIR}")
print(f"[INFO] Output : {OUTPUT_DIR}")
print(f"[INFO] Breeds : {len(breeds)}")

for breed in breeds:
    print(f"       - {breed}")


# ---------------------------------------------------------
# CREATE OUTPUT DIRECTORIES
# ---------------------------------------------------------

for split in ["train", "validation", "test"]:
    for breed in breeds:
        os.makedirs(
            os.path.join(
                OUTPUT_DIR,
                split,
                breed
            ),
            exist_ok=True
        )


# ---------------------------------------------------------
# SPLIT EACH BREED
# ---------------------------------------------------------

total_train = 0
total_val = 0
total_test = 0

print("\n" + "=" * 70)
print("SPLITTING DATA")
print("=" * 70)

for breed in breeds:

    source_breed_dir = os.path.join(
        SOURCE_DIR,
        breed
    )

    images = [
        filename
        for filename in os.listdir(source_breed_dir)
        if os.path.isfile(
            os.path.join(source_breed_dir, filename)
        )
        and os.path.splitext(filename)[1].lower()
        in IMAGE_EXTENSIONS
    ]

    random.shuffle(images)

    total = len(images)

    train_end = int(total * TRAIN_RATIO)

    val_end = train_end + int(
        total * VAL_RATIO
    )

    train_images = images[:train_end]
    val_images = images[train_end:val_end]
    test_images = images[val_end:]

    splits = {
        "train": train_images,
        "validation": val_images,
        "test": test_images
    }

    for split, split_images in splits.items():

        destination_dir = os.path.join(
            OUTPUT_DIR,
            split,
            breed
        )

        for filename in split_images:

            source_file = os.path.join(
                source_breed_dir,
                filename
            )

            destination_file = os.path.join(
                destination_dir,
                filename
            )

            shutil.copy2(
                source_file,
                destination_file
            )

    total_train += len(train_images)
    total_val += len(val_images)
    total_test += len(test_images)

    print(
        f"{breed:25s} "
        f"Total={total:3d} | "
        f"Train={len(train_images):3d} | "
        f"Val={len(val_images):2d} | "
        f"Test={len(test_images):2d}"
    )


# ---------------------------------------------------------
# FINAL SUMMARY
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("DATASET SPLIT COMPLETED")
print("=" * 70)

print(f"\nTotal images      : {total_train + total_val + total_test}")
print(f"Training images   : {total_train}")
print(f"Validation images : {total_val}")
print(f"Test images       : {total_test}")

print(f"\nOutput directory:")
print(OUTPUT_DIR)

print("\n[INFO] Original dataset was not modified.")
print("[INFO] Existing CIFAR-10 dataset was not modified.")