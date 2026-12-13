
import sys
import numpy as np
from pathlib import Path

from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import (
    ExplicitVRLittleEndian,
    SecondaryCaptureImageStorage,
    generate_uid
)

backend_path = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(backend_path))

from dicom_module.deidentification.detect_burned_text import detect_burned_text


# Step 1: Create a smooth grayscale image without text
image = np.tile(
    np.linspace(20, 230, 512, dtype=np.uint8),
    (512, 1)
)

# Step 2: Create DICOM metadata
file_meta = FileMetaDataset()

file_meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
file_meta.MediaStorageSOPInstanceUID = generate_uid()
file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
file_meta.ImplementationClassUID = generate_uid()

output_path = Path(__file__).parent / "synthetic_no_text.dcm"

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
ds.Rows = 512
ds.Columns = 512
ds.SamplesPerPixel = 1
ds.PhotometricInterpretation = "MONOCHROME2"
ds.BitsAllocated = 8
ds.BitsStored = 8
ds.HighBit = 7
ds.PixelRepresentation = 0

ds.WindowCenter = 125
ds.WindowWidth = 256
ds.BurnedInAnnotation = "NO"

ds.PixelData = image.tobytes()

# Step 3: Save synthetic DICOM
ds.save_as(output_path, enforce_file_format=True)

print("Synthetic no-text DICOM created:", output_path)

# Step 4: Run OCR
result = detect_burned_text(str(output_path))

# Step 5: Automated assertions
assert result is not None, "FAIL: OCR returned no result"

assert result["burned_in_annotation"] == "NO", \
    "FAIL: Annotation value incorrect"

assert len(result["detected_text"]) == 0, \
    "FAIL: Unexpected text detected"

assert result["review_required"] is True, \
    "FAIL: Privacy review was not required"

print("\nALL NEGATIVE OCR TESTS PASSED!")
