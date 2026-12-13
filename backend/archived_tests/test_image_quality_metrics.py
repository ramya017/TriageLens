
import sys
from pathlib import Path

backend_path = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(backend_path))

import numpy as np

from dicom_module.quality_gate.image_quality_metrics import (
    calculate_image_quality_metrics
)


# Create a synthetic grayscale image for testing
image = np.random.default_rng(42).random((100, 100)).astype(
    np.float32
)

# Calculate image-quality measurements
results = calculate_image_quality_metrics(image)

print("\nImage Quality Measurements")
print("Blur score:", results["blur_score"])
print("Noise score:", results["noise_score"])
print("Contrast results:", results["contrast"])

# Verify that all measurements are returned
assert "blur_score" in results
assert "noise_score" in results
assert "contrast" in results

print("\nImage quality measurement test passed!")
