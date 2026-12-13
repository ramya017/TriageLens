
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
    "MappingResourceUID"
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

    # Date and time attributes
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
    "SecondaryCaptureDeviceManufacturer"
}



def remove_patient_metadata(ds):

    # Maintain consistent UID replacements
    uid_mapping = {}

    def remap_uid(old_uid):

        if not old_uid:
            return old_uid

        if old_uid not in uid_mapping:
            uid_mapping[old_uid] = generate_uid()

        return uid_mapping[old_uid]

    def clean_dataset(dataset):

        # Remove private metadata
        dataset.remove_private_tags()

        # Iterate over a copy because elements may be deleted
        for element in list(dataset):

            # Remove identifying attributes
            if element.keyword in IDENTIFYING_KEYWORDS:
                del dataset[element.tag]
                continue

            # Recursively process nested sequences
            if element.VR == "SQ":
                for item in element.value:
                    clean_dataset(item)

            # Replace instance-related UIDs
            elif element.VR == "UI":

                if element.keyword in PRESERVED_UID_KEYWORDS:
                    continue

                if isinstance(element.value, (list, tuple)):
                    element.value = [
                        remap_uid(uid) for uid in element.value
                    ]
                else:
                    element.value = remap_uid(element.value)

    # Clean the main dataset
    clean_dataset(ds)

    # Process file metadata using the same UID mapping
    if getattr(ds, "file_meta", None) is not None:
        clean_dataset(ds.file_meta)

    # Assign an anonymous patient identifier
    ds.PatientID = "ANONYMOUS"

    return ds


def deidentify_dicom(input_path, output_path):

    try:
        ds = pydicom.dcmread(input_path)

        ds = remove_patient_metadata(ds)

        ds.save_as(output_path, enforce_file_format=True)

        print("De-identification completed!")
        print("Saved file:", output_path)

        return True

    except Exception as e:
        print("De-identification failed:", str(e))
        return False
