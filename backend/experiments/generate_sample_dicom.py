from pathlib import Path
import numpy as np
import pydicom
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import (
    ExplicitVRLittleEndian,
    SecondaryCaptureImageStorage,
    generate_uid
)

# Create a synthetic grayscale image
image = np.zeros((512, 512), dtype=np.uint8)

# Add artificial shapes to the image
image[100:400, 100:400] = 120
image[150:350, 150:350] = 200

# Create DICOM metadata
file_meta = FileMetaDataset()

file_meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
file_meta.MediaStorageSOPInstanceUID = generate_uid()
file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
output_path = Path(__file__).resolve().parents[1] / "synthetic_upload_test.dcm"

# Create DICOM dataset
ds = FileDataset(
    str(output_path),
    {},
    file_meta=file_meta,
    preamble=b"\0" * 128
)

# Add basic information
ds.SOPClassUID = SecondaryCaptureImageStorage
ds.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
ds.StudyInstanceUID = generate_uid()
ds.SeriesInstanceUID = generate_uid()

ds.PatientName = "TEST^PATIENT"
ds.PatientID = "TEST001"
ds.Modality = "OT"

# Image information
ds.Rows = 512
ds.Columns = 512
ds.SamplesPerPixel = 1
ds.PhotometricInterpretation = "MONOCHROME2"
ds.BitsAllocated = 8
ds.BitsStored = 8
ds.HighBit = 7
ds.PixelRepresentation = 0

# Store image pixels
ds.PixelData = image.tobytes()

# Save DICOM file
ds.save_as(str(output_path), enforce_file_format=True)
print(f"Synthetic DICOM created: {output_path}")