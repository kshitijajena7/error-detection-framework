import os
import shutil
import random

SOURCE_DIR = r"data\Dog_Breed_Failure_Dataset"
OUTPUT_DIR = r"data\Dog_Breed_Failure_Dataset_Split"

SEED = 42

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

random.seed(SEED)

# Standard class names
CLASS_NAMES = {
    "Alaskan Malamute": "Alaskan_Malamute",
    "Doberman": "Doberman",
    "German Shepherd": "German_Shepherd",
    "Golden Retriever": "Golden_Retriever",
    "Labrador Retriever": "Labrador_Retriever",
    "Siberian husky": "Siberian_Husky",
}

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

# Create output folders
for split in ["train", "validation", "test"]:
    for class_name in CLASS_NAMES.values():
        os.makedirs(
            os.path.join(OUTPUT_DIR, split, class_name),
            exist_ok=True
        )

total = 0

for original_class, new_class in CLASS_NAMES.items():

    source_class_dir = os.path.join(SOURCE_DIR, original_class)

    images = [
        f for f in os.listdir(source_class_dir)
        if os.path.isfile(os.path.join(source_class_dir, f))
        and os.path.splitext(f)[1].lower() in VALID_EXTENSIONS
    ]

    random.shuffle(images)

    n = len(images)

    train_end = int(n * TRAIN_RATIO)
    val_end = train_end + int(n * VAL_RATIO)

    train_images = images[:train_end]
    val_images = images[train_end:val_end]
    test_images = images[val_end:]

    splits = {
        "train": train_images,
        "validation": val_images,
        "test": test_images,
    }

    print(f"\n{original_class}")
    print(f"  Train:      {len(train_images)}")
    print(f"  Validation: {len(val_images)}")
    print(f"  Test:       {len(test_images)}")

    for split, split_images in splits.items():

        destination = os.path.join(
            OUTPUT_DIR,
            split,
            new_class
        )

        for image_name in split_images:

            source = os.path.join(
                source_class_dir,
                image_name
            )

            target = os.path.join(
                destination,
                image_name
            )

            shutil.copy2(source, target)

            total += 1

print("\n======================================")
print("DATASET SPLIT COMPLETE")
print("======================================")

print(f"Total images copied: {total}")
print(f"Random seed: {SEED}")
print("Train: 70%")
print("Validation: 15%")
print("Test: 15%")