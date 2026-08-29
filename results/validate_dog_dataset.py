import os
import hashlib
from PIL import Image
from collections import Counter

DATASET_DIR = r"data\Dog_Breed_Failure_Dataset"

valid_extensions = {".jpg", ".jpeg", ".png", ".webp"}

total = 0
bad_images = []
dimensions = Counter()
hashes = {}
duplicates = []

class_counts = Counter()

for breed in sorted(os.listdir(DATASET_DIR)):
    breed_path = os.path.join(DATASET_DIR, breed)

    if not os.path.isdir(breed_path):
        continue

    for filename in os.listdir(breed_path):
        filepath = os.path.join(breed_path, filename)

        if not os.path.isfile(filepath):
            continue

        ext = os.path.splitext(filename)[1].lower()

        if ext not in valid_extensions:
            continue

        total += 1
        class_counts[breed] += 1

        # Check image
        try:
            with Image.open(filepath) as img:
                img.verify()

            with Image.open(filepath) as img:
                dimensions[img.size] += 1

        except Exception as e:
            bad_images.append((filepath, str(e)))
            continue

        # Exact duplicate check
        with open(filepath, "rb") as f:
            file_hash = hashlib.md5(f.read()).hexdigest()

        if file_hash in hashes:
            duplicates.append(
                (filepath, hashes[file_hash])
            )
        else:
            hashes[file_hash] = filepath


print("\n========== DATASET VALIDATION ==========")

print(f"\nTotal valid image files: {total}")

print("\nClass distribution:")
for breed, count in class_counts.items():
    print(f"  {breed}: {count}")

print("\nNumber of unique image dimensions:", len(dimensions))

print("\nMost common dimensions:")
for size, count in dimensions.most_common(10):
    print(f"  {size}: {count} images")

print("\nCorrupted/unreadable images:", len(bad_images))

if bad_images:
    print("\nBad images:")
    for path, error in bad_images:
        print(path)
        print(" ", error)

print("\nExact duplicate images:", len(duplicates))

if duplicates:
    print("\nDuplicates:")
    for duplicate, original in duplicates[:20]:
        print(f"  {duplicate}")
        print(f"  SAME AS: {original}")

print("\n========================================")