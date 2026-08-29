from pathlib import Path
from PIL import Image, ImageDraw
import pandas as pd
import re

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"
DB = R / "dog_breed"

CSV = DB / "dog_breed_interventions.csv"
OUT = DB / "category_proofs"
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(CSV)

CATEGORIES = [
    "Similar Breed Error",
    "High Confidence Wrong Prediction",
    "Low Confidence Error",
    "Ambiguous Image Error",
    "Other Classification Error",
]


def find_image(kind, sample):

    patterns = [
        f"*test_{sample:03d}.png",
        f"*sample_{sample:03d}.png",
        f"*test_{sample:02d}.png",
        f"*sample_{sample:02d}.png",
    ]

    for pattern in patterns:
        files = list(R.rglob(pattern))

        for f in files:
            p = str(f).lower()

            if "shap_old" in p:
                continue

            if kind == "gradcam":
                if "gradcam" in p:
                    return f

            elif kind == "shap":
                if "shap" in p:
                    return f

    return None


def safe_name(name):
    return re.sub(r"[^a-zA-Z0-9]+", "_", name).strip("_")


created = 0

for category in CATEGORIES:

    data = df[
        df["error_category"] == category
    ].sort_values(
        "confidence",
        ascending=False
    )

    if data.empty:
        print(f"[NONE] {category}")
        continue

    category_dir = OUT / safe_name(category)
    category_dir.mkdir(parents=True, exist_ok=True)

    print()
    print(f"[CATEGORY] {category}")
    print(f"[CASES] {len(data)}")

    for rank, (_, row) in enumerate(data.iterrows(), 1):

        sample = int(row["sample_index"])

        grad = find_image("gradcam", sample)
        shap = find_image("shap", sample)

        if grad is None or shap is None:
            print(f"[SKIP] Sample {sample}: missing image")
            continue

        g = Image.open(grad).convert("RGB")
        s = Image.open(shap).convert("RGB")

        W = 550

        g = g.resize(
            (W, int(g.height * W / g.width)),
            Image.Resampling.LANCZOS
        )

        s = s.resize(
            (W, int(s.height * W / s.width)),
            Image.Resampling.LANCZOS
        )

        header = 190
        H = max(g.height, s.height)

        canvas = Image.new(
            "RGB",
            (W * 2, H + header),
            "white"
        )

        canvas.paste(g, (0, header))
        canvas.paste(s, (W, header))

        draw = ImageDraw.Draw(canvas)

        text = (
            f"{category}\n"
            f"Case {rank} | Sample {sample}\n"
            f"Actual: {row['actual_class']} -> "
            f"Predicted: {row['predicted_class']}\n"
            f"Confidence: {float(row['confidence']):.2%}\n"
            f"Intervention: {row['specific_intervention']}"
        )

        draw.multiline_text(
            (15, 12),
            text,
            fill="black",
            spacing=6
        )

        filename = (
            category_dir /
            f"case_{rank:02d}_sample_{sample:03d}.png"
        )

        canvas.save(filename)

        created += 1
        print(f"[SAVED] {filename.name}")


print()
print("=" * 65)
print("DOG BREED CATEGORY PROOF IMAGES")
print("=" * 65)
print(f"Total created: {created}")
print(f"Output       : {OUT}")