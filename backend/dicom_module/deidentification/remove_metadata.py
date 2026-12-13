
import pydicom
from pydicom.uid import generate_uid


PRESERVED_UID_KEYWORDS = {
    "SOPClassUID",
    "ReferencedSOPClassUID",
    "MediaStorageSOPClassUID",
    "TransferSyntaxUID",
    "ImplementationClassUID",
    "RelatedGeneralSOPClassUID",
    "OriginalSpecializedSOPClassUID",
    "CodingSchemeUID",
    "MappingResourceUID",
}


IDENTIFYING_KEYWORDS = {
    "PatientName",
    "PatientID",
    "PatientBirthDate",
    "PatientAddress",
    "PatientTelephoneNumbers",
    "OtherPatientIDs",
    "OtherPatientNames",
    "AccessionNumber",
    "InstitutionName",
    "InstitutionAddress",
    "ReferringPhysicianName",
    "PerformingPhysicianName",
    "OperatorsName",
    "StudyID",
    "StudyDate",
    "SeriesDate",
    "AcquisitionDate",
    "ContentDate",
    "InstanceCreationDate",
    "InstanceCreationTime",
    "AcquisitionTime",
    "StudyTime",
    "SeriesTime",
    "ContentTime",
    "PatientBirthTime",
    "DateOfSecondaryCapture",
    "SecondaryCaptureDeviceManufacturer",
}


def remove_patient_metadata(ds):
    uid_mapping = {}

    def remap_uid(old_uid):
        if not old_uid:
            return old_uid

        old_uid = str(old_uid)

        if old_uid not in uid_mapping:
            uid_mapping[old_uid] = generate_uid()

        return uid_mapping[old_uid]

    def clean_dataset(dataset):
        dataset.remove_private_tags()

        for element in list(dataset):
            if element.keyword in IDENTIFYING_KEYWORDS:
                del dataset[element.tag]
                continue

            if element.VR == "SQ":
                for item in element.value:
                    clean_dataset(item)

            elif element.VR == "UI":
                if element.keyword in PRESERVED_UID_KEYWORDS:
                    continue

                if isinstance(element.value, (list, tuple)):
                    element.value = [
                        remap_uid(uid) for uid in element.value
                    ]
                else:
                    element.value = remap_uid(element.value)

    clean_dataset(ds)

    if getattr(ds, "file_meta", None) is not None:
        clean_dataset(ds.file_meta)

    # Assign a unique pseudonymous identifier.
    ds.PatientID = generate_uid()

    # Record de-identification indicators.
    ds.PatientIdentityRemoved = "YES"
    ds.DeidentificationMethod = (
        "TriageLens metadata removal and UID remapping"
    )

    return ds


def deidentify_dicom(input_path, output_path):
    try:
        ds = pydicom.dcmread(input_path)

        ds = remove_patient_metadata(ds)

        ds.save_as(output_path, enforce_file_format=True)

        print("De-identification completed successfully.")

        return True

    except Exception:
        print("De-identification failed.")

        return False
