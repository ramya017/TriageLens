
import sys
from pathlib import Path

backend_path = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(backend_path))

from dicom_module.quality_gate.decision import evaluate_quality_gate


# Test 1: All checks PASS
pass_results = {
    "metadata": {
        "status": "PASS"
    },
    "blur": {
        "status": "PASS"
    },
    "noise": {
        "status": "PASS"
    }
}

result1 = evaluate_quality_gate(pass_results)

print("\nTest 1 - All PASS")
print(result1)

assert result1["overall_status"] == "PASS"
assert result1["continue_to_analysis"] is True


# Test 2: One WARN, no FAIL
warn_results = {
    "metadata": {
        "status": "PASS"
    },
    "blur": {
        "status": "WARN",
        "reason": "Image sharpness needs review"
    },
    "noise": {
        "status": "PASS"
    }
}

result2 = evaluate_quality_gate(warn_results)

print("\nTest 2 - One WARN")
print(result2)

assert result2["overall_status"] == "WARN"
assert result2["continue_to_analysis"] is True


# Test 3: FAIL overrides WARN
fail_results = {
    "metadata": {
        "status": "PASS"
    },
    "blur": {
        "status": "WARN",
        "reason": "Image sharpness needs review"
    },
    "cropping": {
        "status": "FAIL",
        "reason": "Lung field is cropped"
    }
}

result3 = evaluate_quality_gate(fail_results)

print("\nTest 3 - FAIL overrides WARN")
print(result3)

assert result3["overall_status"] == "FAIL"
assert result3["continue_to_analysis"] is False

print("\nAll quality gate decision tests passed!")
