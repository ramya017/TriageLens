
import sys
from pathlib import Path

backend_path = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(backend_path))

from dicom_module.quality_gate.rotation import assess_rotation


# Synthetic example 1: Equal distances
result1 = assess_rotation(
    left_clavicle=95,
    right_clavicle=225,
    spinal_midline=160
)

print("\nRotation Assessment - Equal Distances")
print(result1)

assert result1["left_distance"] == 65
assert result1["right_distance"] == 65
assert result1["distance_difference"] == 0


# Synthetic example 2: Unequal distances
result2 = assess_rotation(
    left_clavicle=95,
    right_clavicle=235,
    spinal_midline=160
)

print("\nRotation Assessment - Unequal Distances")
print(result2)

assert result2["left_distance"] == 65
assert result2["right_distance"] == 75
assert result2["distance_difference"] == 10

print("\nRotation measurement test passed!")
