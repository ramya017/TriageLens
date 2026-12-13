
from .metadata_validation import assess_dicom_metadata


def evaluate_quality_gate(check_results):

    if not isinstance(check_results, dict):
        raise ValueError("Quality check results must be a dictionary")

    if not check_results:
        raise ValueError("No quality check results provided")

    valid_statuses = {"PASS", "WARN", "FAIL"}
    overall_status = "PASS"
    reasons = []

    for check_name, result in check_results.items():

        if not isinstance(result, dict):
            raise ValueError(f"Invalid result format for {check_name}")

        if "status" not in result:
            raise ValueError(f"Missing status for {check_name}")

        raw_status = result["status"]

        if not isinstance(raw_status, str):
            raise ValueError(f"Status must be a string for {check_name}")

        status = raw_status.strip().upper()

        if status not in valid_statuses:
            raise ValueError(f"Invalid status for {check_name}: {status}")

        if status == "FAIL":
            overall_status = "FAIL"

        elif status == "WARN" and overall_status != "FAIL":
            overall_status = "WARN"

        if status != "PASS":
            reasons.append({
                "check": check_name,
                "status": status,
                "reason": result.get("reason", "No reason provided")
            })

    # Technical quality routing.
    if overall_status == "PASS":
        routing_status = "PASS"
        continue_to_analysis = True

    elif overall_status == "WARN":
        routing_status = "HUMAN_REVIEW_REQUIRED"
        continue_to_analysis = False

    else:
        routing_status = "BLOCKED"
        continue_to_analysis = False

    return {
        "overall_status": overall_status,
        "routing_status": routing_status,
        "reasons": reasons,
        "continue_to_analysis": continue_to_analysis
    }


def evaluate_dicom_quality(ds, image_quality_results=None):

    metadata_results = assess_dicom_metadata(ds)

    if image_quality_results is None:
        image_quality_results = {}

    if not isinstance(image_quality_results, dict):
        raise ValueError("Image quality results must be a dictionary")

    combined_results = dict(metadata_results)

    for check_name, result in image_quality_results.items():

        if check_name in combined_results:
            raise ValueError(f"Duplicate quality check name: {check_name}")

        combined_results[check_name] = result

    decision = evaluate_quality_gate(combined_results)

    return {
        "metadata_checks": metadata_results,
        "image_quality_checks": image_quality_results,
        "decision": decision
    }
