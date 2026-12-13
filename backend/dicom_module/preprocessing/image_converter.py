import cv2
from pydicom.pixels import apply_voi_lut
import pydicom
import numpy as np


def extract_pixel_data(dicom_path):

    # Read DICOM file
    ds = pydicom.dcmread(dicom_path)

    # Check whether image data exists
    if "PixelData" not in ds:
        raise ValueError("DICOM file has no image data")

    # Extract pixel data
    image = ds.pixel_array

    # Display image information
    print("Pixel data extracted successfully!")
    print("Image shape:", image.shape)
    print("Image data type:", image.dtype)
    print("Photometric Interpretation:", ds.PhotometricInterpretation)

    return ds, image

def apply_rescale(ds, image):

    slope = float(getattr(ds, "RescaleSlope", 1))
    intercept = float(getattr(ds, "RescaleIntercept", 0))

    rescaled_image = image.astype(np.float32) * slope + intercept

    print("Rescale Slope:", slope)
    print("Rescale Intercept:", intercept)
    print("Rescaling completed!")

    return rescaled_image

def apply_voi_window(ds, image):

    try:
        voi_image = apply_voi_lut(image, ds)

        print("VOI LUT / Windowing applied successfully!")
        print("VOI output minimum:", voi_image.min())
        print("VOI output maximum:", voi_image.max())

        return voi_image

    except Exception as e:
        print("VOI LUT / Windowing could not be applied:", e)
        raise

def handle_photometric(ds, image):

    image = image.astype(np.float32)

    if ds.PhotometricInterpretation == "MONOCHROME1":

        image = image.max() + image.min() - image

        print("MONOCHROME1: Image polarity inverted")

    elif ds.PhotometricInterpretation == "MONOCHROME2":

        print("MONOCHROME2: Original polarity maintained")

    else:

        raise ValueError("Unsupported photometric interpretation")

    return image

def normalize_image(image):

    image = image.astype(np.float32)

    min_value = np.min(image)
    max_value = np.max(image)

    if max_value == min_value:
        raise ValueError("Image has no intensity variation")

    normalized_image = (
        (image - min_value) / (max_value - min_value)
    )

    print("Intensity normalization completed!")
    print("Normalized minimum:", normalized_image.min())
    print("Normalized maximum:", normalized_image.max())

    return normalized_image


def resize_image(image, target_size):

    resized_image = cv2.resize(
        image,
        target_size,
        interpolation=cv2.INTER_AREA
    )

    print("Image resizing completed!")
    print("Original shape:", image.shape)
    print("Resized shape:", resized_image.shape)

    return resized_image
