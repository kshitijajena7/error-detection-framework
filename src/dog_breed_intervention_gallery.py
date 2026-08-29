from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results" / "dog_breed"

PRED = RESULTS / "predictions_full.csv"
TAX = RESULTS / "categorised_failures.csv"

OUT = RESULTS / "intervention"
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(PRED)
tax = pd.read_csv(TAX)

failures = df[df["correct"] == False].copy()
failures = failures.merge(
    tax[["sample_index", "error_category"]],
    on="sample_index",
    how="left"
)

def find_image(kind, sample):
    patterns = {
        "gradcam": [
            f"*test_{sample:03d}.png",
            f"*test_{sample:02d}.png",
            f"*sample_{sample:03d}.png",
            f"*sample_{sample:02d}.png"
        ],
        "shap": [
            f"*sample_{sample:03d}.png",
            f"*sample_{sample:02d}.png"
        ]
    }

    for pattern in patterns[kind]:
        files = list((ROOT / "results").rglob(pattern))

        # Ignore old SHAP results
        files = [
            f for f in files
            if "shap_old" not in str(f).lower()
        ]

        if files:
            return files[0]

    return None


def intervention(category):
    actions = {
        "Similar Breed Error":
            "Targeted similar-breed augmentation + hard-example mining",

        "High Confidence Wrong Prediction":
            "Hard-example mining + confidence calibration",

        "Low Confidence Error":
            "Difficult-sample augmentation + representative training data",

        "Ambiguous Image Error":
            "Ambiguous-example augmentation + robust feature learning",

        "Rare Class Error":
            "Class balancing + targeted breed augmentation",

        "Background Confusion Error":
            "Background variation + object-focused learning",

        "Pose / Occlusion Error":
            "Pose diversity + occlusion-aware augmentation",

        "Image Quality Error":
            "Image-quality preprocessing + robustness augmentation",

        "Other Classification Error":
            "Grad-CAM/SHAP review + targeted error analysis"
    }

    return actions.get(category, "Targeted error analysis")


created = 0

for _, row in failures.iterrows():

    sample = int(row["sample_index"])
    actual = row["actual_class"]
    predicted = row["predicted_class"]
    confidence = float(row["confidence"])
    category = row["error_category"]

    grad = find_image("gradcam", sample)
    shap = find_image("shap", sample)

    if grad is None or shap is None:
        print(f"[SKIP] Sample {sample}: missing Grad-CAM or SHAP")
        continue

    g = Image.open(grad).convert("RGB")
    s = Image.open(shap).convert("RGB")

    width = 500
    g = g.resize((width, int(g.height * width / g.width)))
    s = s.resize((width, int(s.height * width / s.width)))

    height = max(g.height, s.height)
    header = 150

    canvas = Image.new(
        "RGB",
        (width * 2, height + header),
        "white"
    )

    canvas.paste(g, (0, header))
    canvas.paste(s, (width, header))

    draw = ImageDraw.Draw(canvas)

    text = (
        f"Sample {sample} | "
        f"{actual} -> {predicted}\n"
        f"Confidence: {confidence:.2%}\n"
        f"Error: {category}\n"
        f"Intervention: {intervention(category)}"
    )

    draw.multiline_text(
        (15, 15),
        text,
        fill="black",
        spacing=6
    )

    output = OUT / f"case_{sample:03d}.png"
    canvas.save(output)
    created += 1

    print(f"[SAVED] {output}")

print()
print("=" * 60)
print("INTERVENTION PROOF GALLERY")
print("=" * 60)
print(f"Failures : {len(failures)}")
print(f"Created  : {created}")
print(f"Output   : {OUT}")