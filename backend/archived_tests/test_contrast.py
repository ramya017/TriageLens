
import sys
from pathlib import Path

backend_path = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(backend_path))

from dicom_module.preprocessing.image_converter import (
    extract_pixel_data,
    apply_rescale,
    apply_voi_window,
    handle_photometric,
    normalize_image
)

from dicom_module.quality_gate.contrast import calculate_contrast_score


# Read the sample DICOM
dicom_path = backend_path / "gdcm-CR-MONO1-10-chest.dcm"

ds, image = extract_pixel_data(dicom_path)

# Apply existing preprocessing
rescaled_image = apply_rescale(ds, image)
voi_image = apply_voi_window(ds, rescaled_image)
final_image = handle_photometric(ds, voi_image)
normalized_image = normalize_image(final_image)


# Calculate contrast and intensity measurements
result = calculate_contrast_score(normalized_image)

print("\nContrast and Exposure Measurements")

print("Lower percentile:", result["lower_percentile"])
print("Upper percentile:", result["upper_percentile"])
print("Intensity range:", result["intensity_range"])
print("Mean intensity:", result["mean_intensity"])


# Basic validity checks
assert 0 <= result["lower_percentile"] <= 1
assert 0 <= result["upper_percentile"] <= 1
assert result["intensity_range"] >= 0
assert 0 <= result["mean_intensity"] <= 1

print("\nContrast assessment test passed!")
