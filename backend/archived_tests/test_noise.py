
import sys
from pathlib import Path

backend_path = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(backend_path))

import numpy as np

from dicom_module.preprocessing.image_converter import (
    extract_pixel_data,
    apply_rescale,
    apply_voi_window,
    handle_photometric,
    normalize_image
)

from dicom_module.quality_gate.noise import calculate_noise_score


# Read the sample DICOM
dicom_path = backend_path / "gdcm-CR-MONO1-10-chest.dcm"

ds, image = extract_pixel_data(dicom_path)

# Apply existing preprocessing
rescaled_image = apply_rescale(ds, image)
voi_image = apply_voi_window(ds, rescaled_image)
final_image = handle_photometric(ds, voi_image)
normalized_image = normalize_image(final_image)


# Calculate noise score for original image
original_score = calculate_noise_score(normalized_image)

print("\nOriginal image noise score:", original_score)


# Generate an artificially noisy image
rng = np.random.default_rng(42)

random_noise = rng.normal(
    0,
    0.05,
    normalized_image.shape
).astype(np.float32)

noisy_image = np.clip(
    normalized_image + random_noise,
    0,
    1
)

# Calculate noise score for noisy image
noisy_score = calculate_noise_score(noisy_image)

print("Artificially noisy image score:", noisy_score)


# Verify that artificial noise increases the score
assert noisy_score > original_score

print("\nNoise detection test passed!")
