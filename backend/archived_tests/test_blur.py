
import sys
from pathlib import Path

backend_path = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(backend_path))

import cv2

from dicom_module.preprocessing.image_converter import (
    extract_pixel_data,
    apply_rescale,
    apply_voi_window,
    handle_photometric,
    normalize_image
)

from dicom_module.quality_gate.blur import calculate_blur_score


# Read the sample DICOM
dicom_path = backend_path / "gdcm-CR-MONO1-10-chest.dcm"

ds, image = extract_pixel_data(dicom_path)

# Apply the existing preprocessing steps
rescaled_image = apply_rescale(ds, image)
voi_image = apply_voi_window(ds, rescaled_image)
final_image = handle_photometric(ds, voi_image)
normalized_image = normalize_image(final_image)


# Calculate score for the original image
sharp_score = calculate_blur_score(normalized_image)

print("\nOriginal image blur score:", sharp_score)


# Create an artificially blurred version for testing
blurred_image = cv2.GaussianBlur(
    normalized_image,
    (5, 5),
    0
)

blurred_score = calculate_blur_score(blurred_image)

print("Artificially blurred image score:", blurred_score)


# Check whether the blurred image has a lower score
assert blurred_score < sharp_score

print("\nBlur detection test passed!")
