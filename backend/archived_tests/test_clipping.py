
import sys
from pathlib import Path

backend_path = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(backend_path))

import numpy as np

from dicom_module.quality_gate.contrast import (
    calculate_clipping_score
)


# Create a synthetic grayscale image
image = np.array([
    [0.0, 0.0, 0.2, 0.3],
    [0.1, 0.4, 0.5, 0.6],
    [0.3, 0.7, 0.8, 1.0],
    [0.4, 0.5, 1.0, 1.0]
], dtype=np.float32)


# Define intensity limits
lower_limit = 0.0
upper_limit = 1.0


# Calculate clipping measurements
results = calculate_clipping_score(
    image,
    lower_limit,
    upper_limit
)


# Display results
print("\nClipping Assessment Results")

print(
    "Lower clipped pixels:",
    results["lower_clipped_pixels"]
)

print(
    "Upper clipped pixels:",
    results["upper_clipped_pixels"]
)

print(
    "Lower clipping percentage:",
    results["lower_clipping_percentage"]
)

print(
    "Upper clipping percentage:",
    results["upper_clipping_percentage"]
)


# Verify expected results
assert results["lower_clipped_pixels"] == 2

assert results["upper_clipped_pixels"] == 3

assert results["lower_clipping_percentage"] == 12.5

assert results["upper_clipping_percentage"] == 18.75

print("\nClipping assessment test passed!")
