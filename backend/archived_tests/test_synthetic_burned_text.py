
import numpy as np
import cv2
import pydicom

from pathlib import Path
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import (
    ExplicitVRLittleEndian,
    SecondaryCaptureImageStorage,
    generate_uid
)

import sys

# Locate backend folder
backend_path = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(backend_path))

from dicom_module.deidentification.detect_burned_text import detect_burned_text


# Step 1: Create a blank synthetic image
image = np.full((512, 512), 255, dtype=np.uint8)

# Step 2: Add artificial patient-identifying text
cv2.putText(
    image, "PATIENT: TEST PERSON",
    (35, 160),
    cv2.FONT_HERSHEY_SIMPLEX,
    1.1, 0, 3
)

cv2.putText(
    image, "ID: TEST123",
    (35, 240),
    cv2.FONT_HERSHEY_SIMPLEX,
    1.1, 0, 3
)

# Step 3: Create DICOM file metadata
file_meta = FileMetaDataset()

file_meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
file_meta.MediaStorageSOPInstanceUID = generate_uid()
file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
file_meta.ImplementationClassUID = generate_uid()

# Step 4: Create DICOM dataset
output_path = Path(__file__).parent / "synthetic_burned_text.dcm"

ds = FileDataset(
    str(output_path),
    {},
    file_meta=file_meta,
    preamble=b"\0" * 128
)

ds.SOPClassUID = SecondaryCaptureImageStorage
ds.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
ds.StudyInstanceUID = generate_uid()
ds.SeriesInstanceUID = generate_uid()

ds.Modality = "OT"
ds.PatientName = "SYNTHETIC"
ds.PatientID = "SYNTHETIC123"

ds.Rows = 512
ds.Columns = 512
ds.SamplesPerPixel = 1
ds.PhotometricInterpretation = "MONOCHROME2"
ds.BitsAllocated = 8
ds.BitsStored = 8
ds.HighBit = 7
ds.PixelRepresentation = 0

# Indicate that text is burned into the image
ds.BurnedInAnnotation = "YES"

# Step 5: Store image pixels
ds.PixelData = image.tobytes()

ds.save_as(output_path, enforce_file_format=True)

print("Synthetic DICOM created:", output_path)

# Step 6: Run TriageLens OCR
result = detect_burned_text(str(output_path))

# Step 7: Automated test assertions

assert result is not None, "FAIL: OCR returned no result"

assert result["burned_in_annotation"] == "YES", \
    "FAIL: BurnedInAnnotation was not detected"

assert result["review_required"] is True, \
    "FAIL: Image was not flagged for review"

detected_words = [
    item["text"].upper()
    for item in result["detected_text"]
]

assert "PATIENT:" in detected_words, \
    "FAIL: PATIENT label not detected"

assert "TEST123" in detected_words, \
    "FAIL: Patient ID text not detected"

print("\nALL AUTOMATED OCR TESTS PASSED!")


print("\n----- SYNTHETIC OCR TEST -----")

if result:
    print("Detected Text:", result["detected_text"])
    print("Review Required:", result["review_required"])
else:
    print("OCR test failed!")
