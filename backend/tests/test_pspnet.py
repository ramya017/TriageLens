
import sys
from pathlib import Path

import numpy as np
import pydicom
import pytest
import torch
import torchxrayvision as xrv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_PATH = PROJECT_ROOT / "backend"

sys.path.insert(0, str(BACKEND_PATH))

from dicom_module.quality_gate.pspnet_coverage import (
    assess_pspnet_coverage,
    evaluate_coverage_decision
)

from dicom_module.quality_gate.cropping import (
    assess_lung_boundaries
)

from dicom_module.quality_gate.decision import (
    evaluate_dicom_quality
)


DICOM_PATH = BACKEND_PATH / "gdcm-CR-MONO1-10-chest.dcm"


@pytest.fixture(scope="module")
def chest_data():
    """Load the real chest DICOM and run PSPNet once."""

    assert DICOM_PATH.exists(), "Chest DICOM sample not found"

    ds = pydicom.dcmread(str(DICOM_PATH))

    image = xrv.utils.read_xray_dcm(str(DICOM_PATH))

    coverage_results = assess_pspnet_coverage(image)

    return ds, image, coverage_results


def test_pspnet_segmentation(chest_data):
    """Check that PSPNet detects the required structures."""

    ds, image, results = chest_data

    assert image.ndim == 2

    for structure in ["left_lung", "right_lung", "heart"]:
        assert structure in results
        assert results[structure]["bounding_box"] is not None

        assert not any(
            results[structure]["boundary_contact"].values()
        )


def test_pspnet_coverage_pass(chest_data):
    """Check the real sample's coverage decision."""

    ds, image, results = chest_data

    decision = evaluate_coverage_decision(results)

    assert decision["status"] == "PASS"
    assert decision["lower_lung_edge_visible"] is True
    assert decision["continue_to_analysis"] is True


def test_artificial_bottom_cropping():
    """Check bottom-boundary detection on artificial lung masks."""

    mask = np.zeros((512, 512), dtype=np.uint8)

    # Create an artificial lung region.
    mask[100:500, 150:300] = 1

    original_result = assess_lung_boundaries(mask)

    assert original_result["boundary_contact"]["bottom"] is False

    # Remove the lower part of the mask.
    cropped_mask = mask[:470, :]

    cropped_result = assess_lung_boundaries(cropped_mask)

    assert cropped_result["boundary_contact"]["bottom"] is True


def test_artificial_left_cropping():
    """Check left-boundary detection after artificial cropping."""

    mask = np.zeros((512, 512), dtype=np.uint8)

    mask[100:400, 20:200] = 1

    original_result = assess_lung_boundaries(mask)

    assert original_result["boundary_contact"]["left"] is False

    cropped_mask = mask[:, 25:]

    cropped_result = assess_lung_boundaries(cropped_mask)

    assert cropped_result["boundary_contact"]["left"] is True


def test_artificial_coverage_fail():
    """Check whether bottom contact produces a FAIL decision."""

    coverage_results = {}

    for structure in ["left_lung", "right_lung", "heart"]:
        coverage_results[structure] = {
            "boundary_contact": {
                "top": False,
                "bottom": False,
                "left": False,
                "right": False
            }
        }

    coverage_results["left_lung"]["boundary_contact"]["bottom"] = True

    decision = evaluate_coverage_decision(coverage_results)

    assert decision["status"] == "FAIL"
    assert decision["lower_lung_edge_visible"] is False
    assert decision["continue_to_analysis"] is False


def test_pspnet_quality_gate_pass(chest_data):
    """Check metadata and PSPNet integration for PASS."""

    ds, image, coverage_results = chest_data

    coverage_decision = evaluate_coverage_decision(
        coverage_results
    )

    image_quality_results = {
        "pspnet_coverage": {
            "status": coverage_decision["status"],
            "reason": "; ".join(coverage_decision["reasons"])
        }
    }

    final_results = evaluate_dicom_quality(
        ds,
        image_quality_results
    )

    assert final_results["decision"]["overall_status"] == "PASS"
    assert final_results["decision"]["continue_to_analysis"] is True


def test_pspnet_cropping_quality_gate_fail(chest_data):
    """Check whether simulated PSPNet cropping failure blocks analysis."""

    ds, image, original_results = chest_data

    # Copy results so the original fixture is not modified.
    coverage_results = {
        structure: {
            **result,
            "boundary_contact": dict(result["boundary_contact"])
        }
        for structure, result in original_results.items()
    }

    coverage_results["left_lung"]["boundary_contact"]["bottom"] = True

    coverage_decision = evaluate_coverage_decision(
        coverage_results
    )

    image_quality_results = {
        "pspnet_coverage": {
            "status": coverage_decision["status"],
            "reason": "; ".join(coverage_decision["reasons"])
        }
    }

    final_results = evaluate_dicom_quality(
        ds,
        image_quality_results
    )

    assert coverage_decision["status"] == "FAIL"
    assert coverage_decision["lower_lung_edge_visible"] is False

    assert final_results["decision"]["overall_status"] == "FAIL"
    assert final_results["decision"]["continue_to_analysis"] is False


def test_metadata_failure_quality_gate(chest_data):
    """Check that invalid view metadata blocks the overall gate."""

    ds, image, coverage_results = chest_data

    # Change metadata in memory only.
    test_ds = ds.copy()
    test_ds.ViewPosition = "LATERAL"

    coverage_decision = evaluate_coverage_decision(
        coverage_results
    )

    image_quality_results = {
        "pspnet_coverage": {
            "status": coverage_decision["status"],
            "reason": "; ".join(coverage_decision["reasons"])
        }
    }

    final_results = evaluate_dicom_quality(
        test_ds,
        image_quality_results
    )

    assert final_results["decision"]["overall_status"] == "FAIL"
    assert final_results["decision"]["continue_to_analysis"] is False
