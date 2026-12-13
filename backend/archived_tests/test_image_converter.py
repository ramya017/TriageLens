
import sys
from pathlib import Path

backend_path = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(backend_path))
from dicom_module.preprocessing.image_converter import (
    extract_pixel_data,
    apply_rescale,
    apply_voi_window,
    handle_photometric,
    normalize_image,
    resize_image
)
from dicom_module.preprocessing.image_converter import (
    extract_pixel_data,
    apply_rescale,
    apply_voi_window,
    handle_photometric,
    normalize_image
)
from dicom_module.preprocessing.image_converter import (
    extract_pixel_data,
    apply_rescale,
    apply_voi_window,
    handle_photometric
)
from dicom_module.preprocessing.image_converter import (
    extract_pixel_data,
    apply_rescale,
    apply_voi_window
)

from dicom_module.preprocessing.image_converter import (
    extract_pixel_data,
    apply_rescale
)

dicom_path = backend_path / "gdcm-CR-MONO1-10-chest.dcm"

# Step 1: Extract pixels
ds, image = extract_pixel_data(dicom_path)

# Step 2: Apply rescaling
rescaled_image = apply_rescale(ds, image)

print("Original data type:", image.dtype)
print("Rescaled data type:", rescaled_image.dtype)
print("Original minimum:", image.min())
print("Original maximum:", image.max())
print("Rescaled minimum:", rescaled_image.min())
print("Rescaled maximum:", rescaled_image.max())

print("Rescale test completed!")
# Step 3: Apply VOI LUT / Windowing
voi_image = apply_voi_window(ds, rescaled_image)

print("VOI image shape:", voi_image.shape)
print("VOI image data type:", voi_image.dtype)

print("VOI test completed!")
# Step 4: Handle MONOCHROME1 / MONOCHROME2
final_image = handle_photometric(ds, voi_image)

print("Final image shape:", final_image.shape)
print("Final image data type:", final_image.dtype)
print("Final image minimum:", final_image.min())
print("Final image maximum:", final_image.max())

print("Photometric handling test completed!")

# Step 5: Normalize image intensity
normalized_image = normalize_image(final_image)

print("Normalized image shape:", normalized_image.shape)
print("Normalized image data type:", normalized_image.dtype)

print("Normalization test completed!")

# Step 6: Resize image
# Temporary test size only, not final AI model size
resized_image = resize_image(normalized_image, (224, 224))

print("Resized image shape:", resized_image.shape)
print("Resized image data type:", resized_image.dtype)
print("Resizing test completed!")
