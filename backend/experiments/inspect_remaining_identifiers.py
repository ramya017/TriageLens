
import sys
from pathlib import Path

backend_path = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(backend_path))

import pydicom

dicom_path = backend_path / "deidentified_chest.dcm"
ds = pydicom.dcmread(str(dicom_path))


# Potentially identifying DICOM attributes to inspect
IDENTIFIER_KEYWORDS = {
    "PatientComments",
    "MedicalRecordLocator",
    "MedicalAlerts",
    "PatientInsurancePlanCodeSequence",
    "ReferringPhysicianName",
    "ReferringPhysicianAddress",
    "ReferringPhysicianTelephoneNumbers",
    "PerformingPhysicianName",
    "OperatorsName",
    "InstitutionName",
    "InstitutionAddress",
    "StationName",
    "DeviceSerialNumber",
    "StudyDescription",
    "SeriesDescription",
    "ProtocolName",
    "RequestingPhysician",
    "RequestingService",
    "ScheduledPerformingPhysicianName",
    "ScheduledStationName",
    "PerformedStationName",
    "AdmissionID",
    "IssuerOfPatientID"
}


def inspect_identifiers(dataset, location="Main Dataset"):

    for element in dataset:

        if element.VR == "SQ":

            for index, item in enumerate(element.value):
                inspect_identifiers(
                    item,
                    f"{location} -> {element.keyword}[{index}]"
                )

        elif element.keyword in IDENTIFIER_KEYWORDS:

            print(
                f"Location: {location} | "
                f"Keyword: {element.keyword} | "
                f"Value: {element.value}"
            )


print("REMAINING IDENTIFIER INSPECTION\n")

inspect_identifiers(ds)

print("\nIdentifier inspection completed!")
