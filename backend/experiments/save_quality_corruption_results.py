
import sys
import csv
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_PATH = PROJECT_ROOT / "backend"

sys.path.insert(0, str(BACKEND_PATH))

import cv2
import numpy as np
import torchxrayvision as xrv

from dicom_module.quality_gate.image_quality_metrics import (
    calculate_image_quality_metrics
)

DICOM_PATH = BACKEND_PATH / "gdcm-CR-MONO1-10-chest.dcm"

OUTPUT_PATH = BACKEND_PATH / "experiments" / "quality_corruption_results.csv"

print("Loading original chest X-ray...")
original = xrv.utils.read_xray_dcm(str(DICOM_PATH))

rng = np.random.default_rng(42)

rows = []


def record_metrics(corruption_type, level, image):
    results = calculate_image_quality_metrics(image)

    row = {
        "corruption_type": corruption_type,
        "corruption_level": level,
        "blur_score": results["blur_score"],
        "noise_score": results["noise_score"],
        "contrast_range": results["contrast"]["intensity_range"],
        "mean_intensity": results["contrast"]["mean_intensity"]
    }

    rows.append(row)

    print(
        f"{corruption_type} | {level} | "
        f"Blur: {row['blur_score']:.2f} | "
        f"Noise: {row['noise_score']:.2f} | "
        f"Contrast: {row['contrast_range']:.2f}"
    )


# Original image
record_metrics("original", "none", original)


# Blur experiments
for sigma in [1, 2, 3, 4]:
    blurred = cv2.GaussianBlur(
        original,
        (9, 9),
        sigma
    )

    record_metrics("blur", sigma, blurred)


# Noise experiments
for noise_level in [5, 10, 20, 30, 40]:
    noise = rng.normal(
        0,
        noise_level,
        original.shape
    ).astype(np.float32)

    noisy = original + noise

    record_metrics("noise", noise_level, noisy)


# Contrast experiments
mean_value = np.mean(original)

for factor in [0.8, 0.6, 0.4, 0.2]:
    low_contrast = mean_value + (
        original - mean_value
    ) * factor

    record_metrics("contrast", factor, low_contrast)


# Save results
fieldnames = [
    "corruption_type",
    "corruption_level",
    "blur_score",
    "noise_score",
    "contrast_range",
    "mean_intensity"
]

with open(OUTPUT_PATH, "w", newline="") as csv_file:
    writer = csv.DictWriter(
        csv_file,
        fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerows(rows)


print("\n===================================")
print("CSV SAVED SUCCESSFULLY")
print("===================================")
print("Output:", OUTPUT_PATH)
print("Total records:", len(rows))
