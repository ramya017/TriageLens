
import numpy as np
import torch
import torchxrayvision as xrv

from .cropping import assess_lung_boundaries


# PSPNet segmentation channel numbers
STRUCTURE_CHANNELS = {
    "left_lung": 4,
    "right_lung": 5,
    "heart": 8
}


def assess_pspnet_coverage(dicom_image, return_masks=False):
    """
    Generate lung and heart segmentation masks using PSPNet.

    By default, returns the original coverage measurements.
    If return_masks=True, also returns the segmentation masks.

    dicom_image must be a 2D image normalized to the
    TorchXRayVision expected range [-1024, 1024].
    """

    if dicom_image is None:
        raise ValueError("No DICOM image provided")

    dicom_image = np.asarray(dicom_image)

    if dicom_image.ndim != 2:
        raise ValueError("Expected a 2D DICOM image")

    if not np.isfinite(dicom_image).all():
        raise ValueError("Image contains invalid values")

    if dicom_image.size == 0:
        raise ValueError("DICOM image is empty")

    # Convert image to a PyTorch tensor.
    tensor = torch.from_numpy(
        np.asarray(dicom_image, dtype=np.float32)
    ).unsqueeze(0).unsqueeze(0)

    # Load pretrained PSPNet.
    model = xrv.baseline_models.chestx_det.PSPNet()
    model.eval()

    # Perform segmentation.
    with torch.no_grad():
        output = model(tensor)

    if output.ndim != 4:
        raise ValueError("Unexpected PSPNet output dimensions")

    if output.shape[1] <= max(STRUCTURE_CHANNELS.values()):
        raise ValueError("Required segmentation channels are unavailable")

    # Convert raw segmentation scores into probabilities.
    probabilities = torch.sigmoid(output)

    original_height, original_width = dicom_image.shape

    coverage_results = {}
    segmentation_masks = {}

    for structure_name, channel in STRUCTURE_CHANNELS.items():

        # Extract the segmentation probability map.
        probability_map = probabilities[0, channel]

        # Resize probability map to original image dimensions.
        resized_probabilities = torch.nn.functional.interpolate(
            probability_map.unsqueeze(0).unsqueeze(0),
            size=(original_height, original_width),
            mode="bilinear",
            align_corners=False
        )[0, 0]

        # Convert probabilities into a binary segmentation mask.
        mask = resized_probabilities.cpu().numpy() >= 0.5

        # Preserve the actual segmentation mask.
        segmentation_masks[structure_name] = mask

        # Calculate existing boundary measurements.
        coverage_results[structure_name] = (
            assess_lung_boundaries(mask)
        )

    if return_masks:
        return {
            "coverage": coverage_results,
            "masks": segmentation_masks
        }

    # Preserve original return format for existing callers.
    return coverage_results


def evaluate_coverage_decision(coverage_results):
    """
    Evaluate lung and heart coverage using PSPNet
    segmentation boundary measurements.
    """

    required_structures = [
        "left_lung",
        "right_lung",
        "heart"
    ]

    reasons = []

    if not isinstance(coverage_results, dict):
        raise ValueError("Coverage results must be a dictionary")

    for structure in required_structures:

        if structure not in coverage_results:
            raise ValueError(
                f"Missing coverage result: {structure}"
            )

    for structure in required_structures:

        boundary_contact = coverage_results[structure][
            "boundary_contact"
        ]

        for boundary, contact in boundary_contact.items():

            if contact:
                if structure == "heart":
                    reasons.append(
                        f"Heart touches {boundary} image boundary"
                    )
                else:
                    reasons.append(
                        f"{structure} touches {boundary} image boundary"
                    )

    left_bottom_visible = (
        not coverage_results["left_lung"]
        ["boundary_contact"]["bottom"]
    )

    right_bottom_visible = (
        not coverage_results["right_lung"]
        ["boundary_contact"]["bottom"]
    )

    lower_lung_edge_visible = (
        left_bottom_visible and right_bottom_visible
    )

    if not lower_lung_edge_visible:
        reasons.append(
            "Lower lung edge is not visible"
        )

    if reasons:
        status = "FAIL"
    else:
        status = "PASS"
        reasons.append(
            "Both lungs and heart have no detected boundary contact"
        )

    return {
        "status": status,
        "reasons": reasons,
        "lower_lung_edge_visible": lower_lung_edge_visible,
        "continue_to_analysis": status == "PASS"
    }
