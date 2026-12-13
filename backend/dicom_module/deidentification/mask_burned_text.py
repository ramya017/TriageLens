
from pathlib import Path

import numpy as np
import pydicom

from pydicom.uid import (
    ExplicitVRLittleEndian,
    ImplicitVRLittleEndian
)

from dicom_module.deidentification.detect_burned_text import (
    detect_burned_text
)


SUPPORTED_TRANSFER_SYNTAXES = {
    str(ExplicitVRLittleEndian),
    str(ImplicitVRLittleEndian)
}


def validate_dicom_for_masking(ds):

    if getattr(ds, "NumberOfFrames", 1) != 1:
        raise ValueError("Multi-frame DICOM is not supported")

    if getattr(ds, "SamplesPerPixel", None) != 1:
        raise ValueError("Only grayscale DICOM images are supported")

    if getattr(ds, "PhotometricInterpretation", None) not in {
        "MONOCHROME1",
        "MONOCHROME2"
    }:
        raise ValueError("Unsupported photometric interpretation")

    if getattr(ds, "BitsAllocated", None) not in {8, 16}:
        raise ValueError("Only 8-bit and 16-bit images are supported")

    if getattr(ds, "PixelRepresentation", None) != 0:
        raise ValueError("Signed pixel data is not supported")

    transfer_syntax = str(
        getattr(ds.file_meta, "TransferSyntaxUID", "")
    )

    if transfer_syntax not in SUPPORTED_TRANSFER_SYNTAXES:
        raise ValueError("Compressed or unsupported transfer syntax")

    if "PixelData" not in ds:
        raise ValueError("DICOM pixel data is missing")

    image = ds.pixel_array

    if image.ndim != 2:
        raise ValueError("Expected a two-dimensional grayscale image")

    if image.dtype.kind != "u":
        raise ValueError("Expected unsigned pixel data")

    return image


def validate_text_regions(detected_text, rows, columns):

    if not isinstance(detected_text, list):
        raise ValueError("OCR detections must be a list")

    validated_regions = []

    for item in detected_text:

        if not isinstance(item, dict):
            raise ValueError("Invalid OCR detection")

        coordinates = [
            item.get("left"),
            item.get("top"),
            item.get("width"),
            item.get("height")
        ]

        if any(
            not isinstance(value, (int, np.integer))
            or isinstance(value, bool)
            for value in coordinates
        ):
            raise ValueError("Invalid OCR coordinates")

        left, top, width, height = coordinates

        if (
            left < 0
            or top < 0
            or width <= 0
            or height <= 0
            or left + width > columns
            or top + height > rows
        ):
            raise ValueError("OCR region is outside image boundaries")

        validated_regions.append({
            "left": left,
            "top": top,
            "width": width,
            "height": height
        })

    return validated_regions


def mask_burned_text(
    input_path,
    output_path,
    ocr_result
):

    input_path = Path(input_path)
    output_path = Path(output_path)

    if input_path.resolve() == output_path.resolve():
        raise ValueError("Original DICOM cannot be overwritten")

    if not input_path.is_file():
        raise FileNotFoundError("Input DICOM file does not exist")

    if output_path.exists():
        raise FileExistsError(
            "Output file already exists. Original output will not be overwritten."
        )

    if not isinstance(ocr_result, dict):
        raise ValueError("Invalid OCR result")

    if ocr_result.get("status") != "SUCCESS":
        return {
            "status": "BLOCKED",
            "reason": "OCR detection was unsuccessful",
            "human_review_required": True,
            "output_file": None
        }

    detected_text = ocr_result.get("detected_text")

    if not detected_text:
        return {
            "status": "NO_REDACTION_NEEDED",
            "reason": "OCR detected no text; this does not prove PHI absence",
            "human_review_required": True,
            "output_file": None
        }

    ds = pydicom.dcmread(str(input_path))

    try:
        image = validate_dicom_for_masking(ds)

        regions = validate_text_regions(
            detected_text,
            image.shape[0],
            image.shape[1]
        )

    except Exception as error:

        return {
            "status": "BLOCKED",
            "reason": str(error),
            "human_review_required": True,
            "output_file": None
        }

    # OCR coordinates alone cannot establish that a region is
    # outside the lungs, heart, or other important anatomy.
    # Therefore, automatic masking is not enabled yet.

    return {
        "status": "HUMAN_REVIEW_REQUIRED",
        "reason": (
            "Text regions were validated, but their anatomical "
            "safety has not been established."
        ),
        "detected_regions": len(regions),
        "human_review_required": True,
        "output_file": None
    }


def verify_redacted_dicom(dicom_path):

    dicom_path = Path(dicom_path)

    if not dicom_path.is_file():
        return {
            "status": "VERIFICATION_UNAVAILABLE",
            "reason": "Redacted DICOM file does not exist",
            "human_review_required": True
        }

    ocr_result = detect_burned_text(str(dicom_path))

    if ocr_result.get("status") != "SUCCESS":
        return {
            "status": "VERIFICATION_UNAVAILABLE",
            "reason": "OCR verification failed",
            "human_review_required": True
        }

    if ocr_result.get("detected_text"):
        return {
            "status": "TEXT_STILL_DETECTED",
            "remaining_text_regions": len(
                ocr_result["detected_text"]
            ),
            "human_review_required": True
        }

    return {
        "status": "NO_OCR_TEXT_DETECTED",
        "reason": (
            "OCR found no visible text. This does not guarantee "
            "complete removal of identifying information."
        ),
        "human_review_required": True
    }
