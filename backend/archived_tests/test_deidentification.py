
import sys
from pathlib import Path

backend_path = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(backend_path))

import pydicom

from dicom_module.deidentification.remove_metadata import (
    deidentify_dicom
)

input_file = backend_path / "gdcm-CR-MONO1-10-chest.dcm"
output_file = backend_path / "deidentified_chest.dcm"

# Read original DICOM for UID comparison
original_ds = pydicom.dcmread(str(input_file))

original_sop_class_uid = original_ds.SOPClassUID
original_transfer_syntax_uid = original_ds.file_meta.TransferSyntaxUID
original_sop_instance_uid = original_ds.SOPInstanceUID

# Perform de-identification
success = deidentify_dicom(str(input_file), str(output_file))

if success:

    ds = pydicom.dcmread(str(output_file))

    print("\nDE-IDENTIFICATION TEST")

    print("Patient Name:", getattr(ds, "PatientName", "Removed"))
    print("Patient ID:", ds.PatientID)
    print("Institution:", getattr(ds, "InstitutionName", "Removed"))
    print("Accession Number:", getattr(ds, "AccessionNumber", "Removed"))

    print("\nIMAGE VERIFICATION")
    print("Image Rows:", ds.Rows)
    print("Image Columns:", ds.Columns)

    image = ds.pixel_array
    print("Image Shape:", image.shape)
    print("Image preserved successfully!")

    print("\nUID VERIFICATION")

    # Class UID must remain unchanged
    assert ds.SOPClassUID == original_sop_class_uid
    print("SOP Class UID preserved: PASS")

    # Transfer syntax must remain unchanged
    assert ds.file_meta.TransferSyntaxUID == original_transfer_syntax_uid
    print("Transfer Syntax UID preserved: PASS")

    # Instance UID must be replaced
    assert ds.SOPInstanceUID != original_sop_instance_uid
    print("SOP Instance UID replaced: PASS")

    # File Meta and dataset instance UIDs must match
    assert (
        ds.file_meta.MediaStorageSOPInstanceUID
        == ds.SOPInstanceUID
    )
    print("Media Storage SOP Instance UID consistency: PASS")

    print("\nAll de-identification checks passed!")

else:
    raise RuntimeError("De-identification failed")
