
VALID_OOD_STATUSES = {
    "IN_DISTRIBUTION",
    "OUT_OF_DISTRIBUTION",
    "UNCERTAIN",
    "NOT_AVAILABLE"
}


def validate_ood_result(result):

    if not isinstance(result, dict):
        raise ValueError("OOD result must be a dictionary")

    status = result.get("status")

    if not isinstance(status, str):
        raise ValueError("OOD status must be a string")

    status = status.strip().upper()

    if status not in VALID_OOD_STATUSES:
        raise ValueError(f"Invalid OOD status: {status}")

    reason = result.get("reason", "No reason provided")

    if not isinstance(reason, str):
        raise ValueError("OOD reason must be a string")

    return {
        "status": status,
        "reason": reason,
        "method": result.get("method", "Not specified"),
        "score": result.get("score"),
        "implemented": status != "NOT_AVAILABLE"
    }
