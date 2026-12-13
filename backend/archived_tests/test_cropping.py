
import sys
from pathlib import Path

backend_path = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(backend_path))

import numpy as np

from dicom_module.quality_gate.cropping import (
    assess_lung_boundaries
)


# Create a synthetic 100 x 100 mask
# This represents a lung region away from image boundaries

lung_mask = np.zeros((100, 100), dtype=np.uint8)

lung_mask[15:85, 20:80] = 1


# Assess lung boundaries
result = assess_lung_boundaries(lung_mask)


print("\nLung Boundary Assessment")

print("Image dimensions:",
      result["image_height"],
      "x",
      result["image_width"])

print("Bounding box:", result["bounding_box"])

print("Boundary margins:", result["boundary_margins"])

print("Boundary contact:", result["boundary_contact"])


# Verify expected results
assert result["bounding_box"]["top"] == 15
assert result["bounding_box"]["bottom"] == 84
assert result["bounding_box"]["left"] == 20
assert result["bounding_box"]["right"] == 79

assert not any(result["boundary_contact"].values())

print("\nCropping assessment test passed!")
