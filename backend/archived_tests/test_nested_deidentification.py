
import sys
from pathlib import Path

backend_path = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(backend_path))

from pydicom.dataset import Dataset
from pydicom.sequence import Sequence

from dicom_module.deidentification.remove_metadata import (
    remove_patient_metadata
)


# Create a sample DICOM dataset
ds = Dataset()

ds.PatientName = "TEST^PATIENT"
ds.PatientID = "TEST123"
ds.SOPClassUID = "1.2.840.10008.5.1.4.1.1.1"
ds.SOPInstanceUID = "1.2.3.4.5.6.7"

# Create a nested sequence
nested_item = Dataset()
nested_item.PatientName = "NESTED^PATIENT"
nested_item.PatientID = "NESTED123"

inner_sequence = Sequence([nested_item])

outer_item = Dataset()
outer_item.add_new((0x0008, 0x1115), "SQ", inner_sequence)

ds.add_new((0x0008, 0x1115), "SQ", Sequence([outer_item]))

print("Before de-identification:")
print("Top-level PatientName:", ds.PatientName)
print(
    "Nested PatientName:",
    ds[(0x0008, 0x1115)].value[0][(0x0008, 0x1115)].value[0].PatientName
)

# Run de-identification
cleaned_ds = remove_patient_metadata(ds)

print("\nAfter de-identification:")

# Verify top-level identifiers
assert "PatientName" not in cleaned_ds
assert cleaned_ds.PatientID == "ANONYMOUS"

# Navigate into nested sequence
nested_patient = (
    cleaned_ds[(0x0008, 0x1115)]
    .value[0][(0x0008, 0x1115)]
    .value[0]
)

# Verify nested identifiers are removed
assert "PatientName" not in nested_patient
assert "PatientID" not in nested_patient

print("Top-level PatientName removed: PASS")
print("Top-level PatientID anonymized: PASS")
print("Nested PatientName removed: PASS")
print("Nested PatientID removed: PASS")

print("\nNested de-identification test passed!")
