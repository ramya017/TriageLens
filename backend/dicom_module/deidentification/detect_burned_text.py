
import pydicom
import cv2
import pytesseract
import numpy as np

from pydicom.pixels import apply_voi_lut


def convert_dicom_for_ocr(ds):

    # Extract original DICOM pixel data
    original_image = ds.pixel_array

    # Apply DICOM VOI LUT / windowing when available
    try:
        image = apply_voi_lut(original_image, ds)
    except Exception:
        image = original_image.astype(np.float32)

    image = image.astype(np.float32)

    # Normalize for OCR only
    min_value = np.min(image)
    max_value = np.max(image)

    if max_value == min_value:
        raise ValueError("DICOM image has no intensity variation")

    image = (image - min_value) / (max_value - min_value)
    image = (image * 255).astype(np.uint8)

    # MONOCHROME1 requires inverse display polarity
    if ds.PhotometricInterpretation == "MONOCHROME1":
        image = 255 - image

    return image


def detect_burned_text(dicom_path):

    try:

        # Step 1: Read DICOM
        ds = pydicom.dcmread(dicom_path)

        # Step 2: Check annotation attribute
        annotation = getattr(ds, "BurnedInAnnotation", "UNKNOWN")

        # Step 3: Convert image for OCR
        image = convert_dicom_for_ocr(ds)

        # Step 4: OCR preprocessing
        processed_image = cv2.medianBlur(image, 3)

        # Step 5: Detect text
        ocr_data = pytesseract.image_to_data(
            processed_image,
            lang="eng",
            output_type=pytesseract.Output.DICT
        )

        # Step 6: Collect detected text
        text_results = []

        for i, text in enumerate(ocr_data["text"]):

            text = text.strip()

            if text:
                text_results.append({
                    "text": text,
                    "left": ocr_data["left"][i],
                    "top": ocr_data["top"][i],
                    "width": ocr_data["width"][i],
                    "height": ocr_data["height"][i],
                    "confidence": ocr_data["conf"][i]
                })

        # Step 7: Privacy review decision
        # OCR cannot certify that an image is free of identifying text.
        review_required = True

        print("Burned In Annotation:", annotation)
        print("Review Required:", review_required)

        return {
            "burned_in_annotation": annotation,
            "detected_text": text_results,
            "review_required": review_required,
            "status": "SUCCESS",
            "error": None
        }

    except Exception as e:

        print("OCR Error:", str(e))

        # Fail-closed result:
        # OCR failure must never be treated as a successful privacy check.
        return {
            "burned_in_annotation": "UNKNOWN",
            "detected_text": [],
            "review_required": True,
            "status": "ERROR",
            "error": str(e)
        }
