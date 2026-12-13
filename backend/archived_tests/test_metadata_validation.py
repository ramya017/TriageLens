
import sys
from pathlib import Path

backend_path = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(backend_path))

from pydicom.dataset import Dataset

from dicom_module.quality_gate.metadata_validation import (
    assess_dicom_metadata
)

# Test 1: Valid frontal chest X-ray
valid_ds = Dataset()

valid_ds.Modality = "CR"
valid_ds.BodyPartExamined = "CHEST"
valid_ds.ViewPosition = "PA"
valid_ds.PixelData = b"synthetic pixel data"

result1 = assess_dicom_metadata(valid_ds)

print("\nTest 1 - Valid chest X-ray")
print(result1)

assert all(
    result["status"] == "PASS"
    for result in result1.values()
)


# Test 2: Wrong body part
wrong_body_ds = Dataset()

wrong_body_ds.Modality = "CR"
wrong_body_ds.BodyPartExamined = "KNEE"
wrong_body_ds.ViewPosition = "PA"
wrong_body_ds.PixelData = b"synthetic pixel data"

result2 = assess_dicom_metadata(wrong_body_ds)

print("\nTest 2 - Wrong body part")
print(result2)

assert result2["body_part"]["status"] == "FAIL"


# Test 3: Missing pixel data
missing_pixel_ds = Dataset()

missing_pixel_ds.Modality = "DX"
missing_pixel_ds.BodyPartExamined = "CHEST"
missing_pixel_ds.ViewPosition = "AP"

result3 = assess_dicom_metadata(missing_pixel_ds)

print("\nTest 3 - Missing pixel data")
print(result3)

assert result3["pixel_data"]["status"] == "FAIL"


print("\nAll metadata validation tests passed!")
