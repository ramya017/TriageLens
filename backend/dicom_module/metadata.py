
# DICOM Metadata Extraction

def extract_metadata(ds):

    # Patient identifying information
    patient_info = {
        "PatientName": getattr(ds, "PatientName", None),
        "PatientID": getattr(ds, "PatientID", None),
        "PatientBirthDate": getattr(ds, "PatientBirthDate", None),
        "PatientSex": getattr(ds, "PatientSex", None)
    }

    # Technical image information
    image_info = {
        "Modality": getattr(ds, "Modality", None),
        "Rows": getattr(ds, "Rows", None),
        "Columns": getattr(ds, "Columns", None),
        "PhotometricInterpretation": getattr(
            ds, "PhotometricInterpretation", None
        ),
        "BitsAllocated": getattr(ds, "BitsAllocated", None)
    }

    # Other identifying information
    institution_info = {
        "InstitutionName": getattr(ds, "InstitutionName", None),
        "StudyDate": getattr(ds, "StudyDate", None),
        "AccessionNumber": getattr(ds, "AccessionNumber", None)
    }

    return {
        "patient_info": patient_info,
        "image_info": image_info,
        "institution_info": institution_info
    }
