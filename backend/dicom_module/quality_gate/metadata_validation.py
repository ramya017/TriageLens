
def assess_dicom_metadata(ds):

    results = {}

    # 1. Check modality
    modality = str(getattr(ds, "Modality", "")).strip().upper()

    if modality in {"CR", "DX"}:
        results["modality"] = {
            "status": "PASS",
            "reason": f"Supported X-ray modality: {modality}"
        }
    else:
        results["modality"] = {
            "status": "FAIL",
            "reason": f"Unsupported or missing modality: {modality or 'Unknown'}"
        }

    # 2. Check body part
    body_part = str(
        getattr(ds, "BodyPartExamined", "")
    ).strip().upper()

    if body_part == "CHEST":
        results["body_part"] = {
            "status": "PASS",
            "reason": "Chest image confirmed"
        }
    else:
        results["body_part"] = {
            "status": "FAIL",
            "reason": f"Unsupported or missing body part: {body_part or 'Unknown'}"
        }

    # 3. Check view position
    view_position = str(
        getattr(ds, "ViewPosition", "")
    ).strip().upper()

    if view_position in {"PA", "AP"}:
        results["view_position"] = {
            "status": "PASS",
            "reason": f"Supported frontal view: {view_position}"
        }
    else:
        results["view_position"] = {
            "status": "FAIL",
            "reason": f"Unsupported or missing view: {view_position or 'Unknown'}"
        }

    # 4. Check pixel data
    if "PixelData" in ds:
        results["pixel_data"] = {
            "status": "PASS",
            "reason": "DICOM pixel data is present"
        }
    else:
        results["pixel_data"] = {
            "status": "FAIL",
            "reason": "DICOM pixel data is missing"
        }

    return results
