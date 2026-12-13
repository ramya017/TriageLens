
import numpy as np


def calculate_contrast_score(image):

    if image is None:
        raise ValueError("No image provided")

    if len(image.shape) != 2:
        raise ValueError("Expected a grayscale image")

    image = image.astype(np.float32)

    lower_percentile = np.percentile(image, 1)
    upper_percentile = np.percentile(image, 99)

    intensity_range = upper_percentile - lower_percentile

    mean_intensity = np.mean(image)

    return {
        "lower_percentile": float(lower_percentile),
        "upper_percentile": float(upper_percentile),
        "intensity_range": float(intensity_range),
        "mean_intensity": float(mean_intensity)
    }


def calculate_clipping_score(
    image,
    lower_limit,
    upper_limit
):

    if image is None:
        raise ValueError("No image provided")

    if len(image.shape) != 2:
        raise ValueError("Expected a grayscale image")

    image = image.astype(np.float32)

    if not np.isfinite(image).all():
        raise ValueError("Image contains invalid values")

    if lower_limit >= upper_limit:
        raise ValueError("Invalid intensity limits")

    total_pixels = image.size

    lower_clipped_pixels = np.count_nonzero(
        image == lower_limit
    )

    upper_clipped_pixels = np.count_nonzero(
        image == upper_limit
    )

    return {
        "lower_clipped_pixels": int(lower_clipped_pixels),
        "upper_clipped_pixels": int(upper_clipped_pixels),
        "lower_clipping_percentage": float(
            lower_clipped_pixels / total_pixels * 100
        ),
        "upper_clipping_percentage": float(
            upper_clipped_pixels / total_pixels * 100
        )
    }
