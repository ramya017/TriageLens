
import sys
from pathlib import Path
from unittest.mock import patch

backend_path = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(backend_path))

from dicom_module.deidentification.detect_burned_text import detect_burned_text

# Use the existing real DICOM sample
dicom_path = backend_path / "gdcm-CR-MONO1-10-chest.dcm"

# Simulate an OCR engine failure
with patch(
    "dicom_module.deidentification.detect_burned_text.pytesseract.image_to_data",
    side_effect=RuntimeError("Simulated OCR engine failure")
):
    result = detect_burned_text(str(dicom_path))

# Verify fail-closed behaviour
assert result is not None
assert result["status"] == "ERROR"
assert result["review_required"] is True
assert result["burned_in_annotation"] == "UNKNOWN"
assert result["error"] == "Simulated OCR engine failure"

print("\nALL OCR ERROR-HANDLING TESTS PASSED!")
print("Status:", result["status"])
print("Review Required:", result["review_required"])
print("Error:", result["error"])
