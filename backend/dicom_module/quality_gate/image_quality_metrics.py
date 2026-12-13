
import cv2
import numpy as np

from .contrast import (
    calculate_contrast_score,
    calculate_clipping_score
)


def calculate_blur_score(image):
    """Calculate image sharpness using Laplacian variance."""

    if image is None:
        raise ValueError("No image provided")

    if len(image.shape) != 2:
        raise ValueError("Expected a grayscale image")

    image = image.astype(np.float32)

    laplacian = cv2.Laplacian(image, cv2.CV_32F)

    return float(laplacian.var())


def calculate_noise_score(image):
    """Estimate fine-scale image noise using median absolute deviation."""

    if image is None:
        raise ValueError("No image provided")

    if len(image.shape) != 2:
        raise ValueError("Expected a grayscale image")

    image = image.astype(np.float32)

    smoothed_image = cv2.medianBlur(image, 3)

    residual = image - smoothed_image

    residual_median = np.median(residual)

    mad = np.median(
        np.abs(residual - residual_median)
    )

    noise_score = mad / 0.6745

    return float(noise_score)


def calculate_image_quality_metrics(
    image,
    clipping_limits=None
):
    """Calculate combined image-quality measurements."""

    if image is None:
        raise ValueError("No image provided")

    blur_score = calculate_blur_score(image)

    noise_score = calculate_noise_score(image)

    contrast_results = calculate_contrast_score(image)

    results = {
        "blur_score": blur_score,
        "noise_score": noise_score,
        "contrast": contrast_results
    }

    if clipping_limits is not None:

        if len(clipping_limits) != 2:
            raise ValueError(
                "Clipping limits must contain lower and upper values"
            )

        lower_limit, upper_limit = clipping_limits

        clipping_results = calculate_clipping_score(
            image,
            lower_limit,
            upper_limit
        )

        results["clipping"] = clipping_results

    return results
