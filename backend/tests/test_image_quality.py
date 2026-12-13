
import sys
from pathlib import Path

import cv2
import numpy as np
import pydicom
import pytest
import torchxrayvision as xrv

BACKEND_PATH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_PATH))

from dicom_module.preprocessing.image_converter import (
    extract_pixel_data,
    apply_rescale,
    apply_voi_window,
    handle_photometric,
    normalize_image,
)

from dicom_module.quality_gate.image_quality_metrics import (
    calculate_image_quality_metrics,
)


# Load the real chest X-ray once for XRV-based tests.
@pytest.fixture(scope="module")
def xrv_image():
    dicom_path = BACKEND_PATH / "gdcm-CR-MONO1-10-chest.dcm"
    return xrv.utils.read_xray_dcm(str(dicom_path))


# Load and preprocess sample DICOM using our own pipeline.
@pytest.fixture(scope="module")
def custom_image():
    dicom_path = BACKEND_PATH / "sample.dcm"

    ds, image = extract_pixel_data(str(dicom_path))
    image = apply_rescale(ds, image)
    image = apply_voi_window(ds, image)
    image = handle_photometric(ds, image)
    image = normalize_image(image)

    return image


# TEST 1: Combined metrics and clipping on raw DICOM pixels.
def test_raw_dicom_combined_metrics():
    dicom_path = BACKEND_PATH / "gdcm-CR-MONO1-10-chest.dcm"

    ds = pydicom.dcmread(str(dicom_path))
    image = ds.pixel_array

    bits = int(ds.BitsStored)

    if int(ds.PixelRepresentation) == 1:
        lower_limit = -(2 ** (bits - 1))
        upper_limit = (2 ** (bits - 1)) - 1
    else:
        lower_limit = 0
        upper_limit = (2 ** bits) - 1

    results = calculate_image_quality_metrics(
        image,
        clipping_limits=(lower_limit, upper_limit),
    )

    assert results["blur_score"] >= 0
    assert results["noise_score"] >= 0
    assert results["contrast"]["intensity_range"] >= 0
    assert "clipping" in results

    assert results["clipping"]["lower_clipped_pixels"] == 6
    assert results["clipping"]["upper_clipped_pixels"] == 0


# TEST 2: Metrics on the XRV-preprocessed real chest X-ray.
def test_xrv_real_dicom_metrics(xrv_image):
    results = calculate_image_quality_metrics(xrv_image)

    assert results["blur_score"] >= 0
    assert results["noise_score"] >= 0
    assert results["contrast"]["intensity_range"] >= 0


# TEST 3: Check metric sensitivity using XRV-preprocessed image.
def test_xrv_metric_sensitivity(xrv_image):
    original = xrv_image

    original_results = calculate_image_quality_metrics(original)

    blurred = cv2.GaussianBlur(original, (9, 9), 2)
    blurred_results = calculate_image_quality_metrics(blurred)

    rng = np.random.default_rng(42)
    noise = rng.normal(
        0, 30, original.shape
    ).astype(np.float32)

    noisy = original + noise
    noisy_results = calculate_image_quality_metrics(noisy)

    mean_value = np.mean(original)
    low_contrast = mean_value + (original - mean_value) * 0.5

    low_contrast_results = calculate_image_quality_metrics(
        low_contrast
    )

    assert (
        blurred_results["blur_score"]
        < original_results["blur_score"]
    )

    assert (
        noisy_results["noise_score"]
        > original_results["noise_score"]
    )

    assert (
        low_contrast_results["contrast"]["intensity_range"]
        < original_results["contrast"]["intensity_range"]
    )


# TEST 4: Check custom preprocessing and its metric sensitivity.
def test_custom_preprocessing_metrics_and_sensitivity(custom_image):
    original = custom_image

    original_results = calculate_image_quality_metrics(original)

    # Blurred image
    blurred = cv2.GaussianBlur(original, (5, 5), 0)
    blurred_results = calculate_image_quality_metrics(blurred)

    # Noisy image
    rng = np.random.default_rng(42)
    noise = rng.normal(
        0, 0.05, original.shape
    ).astype(np.float32)

    noisy = np.clip(original + noise, 0, 1)
    noisy_results = calculate_image_quality_metrics(noisy)

    # Reduced contrast
    mean_value = np.mean(original)
    low_contrast = np.clip(
        mean_value + (original - mean_value) * 0.5,
        0,
        1,
    )

    low_contrast_results = calculate_image_quality_metrics(
        low_contrast
    )

    # Underexposed image
    underexposed = np.clip(original * 0.5, 0, 1)
    underexposed_results = calculate_image_quality_metrics(
        underexposed
    )

    assert original_results["blur_score"] >= 0
    assert original_results["noise_score"] >= 0

    assert (
        blurred_results["blur_score"]
        < original_results["blur_score"]
    )

    assert (
        noisy_results["noise_score"]
        > original_results["noise_score"]
    )

    assert (
        low_contrast_results["contrast"]["intensity_range"]
        < original_results["contrast"]["intensity_range"]
    )

    assert (
        underexposed_results["contrast"]["mean_intensity"]
        < original_results["contrast"]["mean_intensity"]
    )
