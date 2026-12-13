from unittest.mock import patch
from matplotlib import image
import pytest
from fastapi import HTTPException
import sys
from pathlib import Path

# Add backend folder to Python path BEFORE importing project modules
backend_path = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(backend_path))

import asyncio
from io import BytesIO

import cv2
import numpy as np
from starlette.datastructures import UploadFile

from dicom_module.upload import upload_dicom

from dicom_module.preprocessing.image_converter import (
    extract_pixel_data,
    apply_rescale,
    apply_voi_window,
    handle_photometric,
    normalize_image
)

from dicom_module.quality_gate.image_quality_metrics import (
    calculate_blur_score,
    calculate_noise_score
)
from dicom_module.quality_gate.contrast import (
    calculate_contrast_score,
    calculate_clipping_score
)
from dicom_module.quality_gate.cropping import assess_lung_boundaries
from dicom_module.quality_gate.rotation import assess_rotation
from dicom_module.quality_gate.decision import evaluate_quality_gate
from pydicom.dataset import Dataset

from dicom_module.quality_gate.metadata_validation import (
    assess_dicom_metadata
)
from dicom_module.metadata import extract_metadata
import pydicom

from dicom_module.deidentification.remove_metadata import (
    deidentify_dicom
)
from pydicom.sequence import Sequence

from dicom_module.deidentification.remove_metadata import (
    remove_patient_metadata
)
from dicom_module.deidentification.detect_burned_text import (
    detect_burned_text
)
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import (
    ExplicitVRLittleEndian,
    SecondaryCaptureImageStorage,
    generate_uid
)
from unittest.mock import patch
from dicom_module.preprocessing.image_converter import (
    extract_pixel_data,
    apply_rescale,
    apply_voi_window,
    handle_photometric,
    normalize_image,
    resize_image
)
from dicom_module.quality_gate.image_quality_metrics import (
    calculate_image_quality_metrics
)
from dicom_module.quality_gate.decision import evaluate_dicom_quality
from dicom_module.deidentification.mask_burned_text import (
    validate_dicom_for_masking,
    validate_text_regions,
    mask_burned_text,
    verify_redacted_dicom
)

def prepare_chest_xray():

    dicom_path = backend_path / "gdcm-CR-MONO1-10-chest.dcm"

    ds, image = extract_pixel_data(dicom_path)

    rescaled_image = apply_rescale(ds, image)
    voi_image = apply_voi_window(ds, rescaled_image)
    final_image = handle_photometric(ds, voi_image)
    normalized_image = normalize_image(final_image)

    return normalized_image


def test_blur_detection():

    normalized_image = prepare_chest_xray()

    sharp_score = calculate_blur_score(normalized_image)

    print("\nOriginal image blur score:", sharp_score)

    blurred_image = cv2.GaussianBlur(
        normalized_image,
        (5, 5),
        0
    )

    blurred_score = calculate_blur_score(blurred_image)

    print("Artificially blurred image score:", blurred_score)

    assert blurred_score < sharp_score

    print("\nBlur detection test passed!")


def test_noise_detection():

    normalized_image = prepare_chest_xray()

    original_score = calculate_noise_score(normalized_image)

    print("\nOriginal image noise score:", original_score)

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

    noisy_score = calculate_noise_score(noisy_image)

    print("Artificially noisy image score:", noisy_score)

    assert noisy_score > original_score

    print("\nNoise detection test passed!")
def test_contrast_measurements():
    normalized_image = prepare_chest_xray()

    result = calculate_contrast_score(normalized_image)

    assert 0 <= result["lower_percentile"] <= 1
    assert 0 <= result["upper_percentile"] <= 1
    assert result["intensity_range"] >= 0
    assert 0 <= result["mean_intensity"] <= 1
def test_clipping_measurements():
    image = np.array([
        [0.0, 0.0, 0.2, 0.3],
        [0.1, 0.4, 0.5, 0.6],
        [0.3, 0.7, 0.8, 1.0],
        [0.4, 0.5, 1.0, 1.0]
    ], dtype=np.float32)

    results = calculate_clipping_score(
        image,
        lower_limit=0.0,
        upper_limit=1.0
    )

    assert results["lower_clipped_pixels"] == 2
    assert results["upper_clipped_pixels"] == 3
    assert results["lower_clipping_percentage"] == 12.5
    assert results["upper_clipping_percentage"] == 18.75

def test_cropping_assessment():
    lung_mask = np.zeros((100, 100), dtype=np.uint8)

    lung_mask[15:85, 20:80] = 1

    result = assess_lung_boundaries(lung_mask)

    assert result["bounding_box"]["top"] == 15
    assert result["bounding_box"]["bottom"] == 84
    assert result["bounding_box"]["left"] == 20
    assert result["bounding_box"]["right"] == 79

    assert not any(result["boundary_contact"].values())

def test_rotation_assessment():
    # Scenario 1: Equal distances
    result1 = assess_rotation(
        left_clavicle=95,
        right_clavicle=225,
        spinal_midline=160
    )

    assert result1["left_distance"] == 65
    assert result1["right_distance"] == 65
    assert result1["distance_difference"] == 0

    # Scenario 2: Unequal distances
    result2 = assess_rotation(
        left_clavicle=95,
        right_clavicle=235,
        spinal_midline=160
    )

    assert result2["left_distance"] == 65
    assert result2["right_distance"] == 75
    assert result2["distance_difference"] == 10

def test_quality_gate_decisions():

    # Test 1: All checks PASS
    pass_results = {
        "metadata": {"status": "PASS"},
        "blur": {"status": "PASS"},
        "noise": {"status": "PASS"}
    }

    result1 = evaluate_quality_gate(pass_results)

    assert result1["overall_status"] == "PASS"
    assert result1["continue_to_analysis"] is True

    # Test 2: One WARN, no FAIL
    warn_results = {
        "metadata": {"status": "PASS"},
        "blur": {
            "status": "WARN",
            "reason": "Image sharpness needs review"
        },
        "noise": {"status": "PASS"}
    }

    result2 = evaluate_quality_gate(warn_results)

    assert result2["overall_status"] == "WARN"
    assert result2["routing_status"] == "HUMAN_REVIEW_REQUIRED"
    assert result2["continue_to_analysis"] is False

    # Test 3: FAIL overrides WARN
    fail_results = {
        "metadata": {"status": "PASS"},
        "blur": {
            "status": "WARN",
            "reason": "Image sharpness needs review"
        },
        "cropping": {
            "status": "FAIL",
            "reason": "Lung field is cropped"
        }
    }

    result3 = evaluate_quality_gate(fail_results)

    assert result3["overall_status"] == "FAIL"
    assert result3["continue_to_analysis"] is False

def test_dicom_metadata_validation():

    # Test 1: Valid frontal chest X-ray
    valid_ds = Dataset()

    valid_ds.Modality = "CR"
    valid_ds.BodyPartExamined = "CHEST"
    valid_ds.ViewPosition = "PA"
    valid_ds.PixelData = b"synthetic pixel data"

    result1 = assess_dicom_metadata(valid_ds)

    assert all(
        result["status"] == "PASS"
        for result in result1.values()
    )

    # Test 2: Wrong body part
    wrong_body_ds = Dataset()

    wrong_body_ds.Modality = "CR"
    wrong_body_ds.BodyPartExamined = "KNEE"
    wrong_body_ds.ViewPosition = "PA"
    wrong_body_ds.PixelData = b"synthetic pixel data"

    result2 = assess_dicom_metadata(wrong_body_ds)

    assert result2["body_part"]["status"] == "FAIL"

    # Test 3: Missing pixel data
    missing_pixel_ds = Dataset()

    missing_pixel_ds.Modality = "DX"
    missing_pixel_ds.BodyPartExamined = "CHEST"
    missing_pixel_ds.ViewPosition = "AP"

    result3 = assess_dicom_metadata(missing_pixel_ds)

    assert result3["pixel_data"]["status"] == "FAIL"
def test_metadata_extraction():

    dicom_path = backend_path / "gdcm-CR-MONO1-10-chest.dcm"

    ds, image = extract_pixel_data(dicom_path)

    metadata = extract_metadata(ds)

    # Verify all three metadata categories
    assert "patient_info" in metadata
    assert "image_info" in metadata
    assert "institution_info" in metadata

    # Verify patient information fields
    assert "PatientName" in metadata["patient_info"]
    assert "PatientID" in metadata["patient_info"]

    # Verify image information
    assert metadata["image_info"]["Modality"] == "CR"
    assert metadata["image_info"]["Rows"] == image.shape[0]
    assert metadata["image_info"]["Columns"] == image.shape[1]

    # Verify institution information fields
    assert "InstitutionName" in metadata["institution_info"]
    assert "StudyDate" in metadata["institution_info"]
def test_dicom_deidentification(tmp_path):

    input_file = backend_path / "gdcm-CR-MONO1-10-chest.dcm"
    output_file = tmp_path / "deidentified_chest.dcm"

    # Read original DICOM
    original_ds = pydicom.dcmread(str(input_file))

    original_sop_class_uid = original_ds.SOPClassUID
    original_transfer_syntax_uid = original_ds.file_meta.TransferSyntaxUID
    original_sop_instance_uid = original_ds.SOPInstanceUID

    # Perform de-identification
    success = deidentify_dicom(
        str(input_file),
        str(output_file)
    )

    assert success is True
    assert output_file.exists()

    # Read de-identified DICOM
    ds = pydicom.dcmread(str(output_file))

    # Verify identifying metadata handling
    assert ds.PatientID != "ANONYMOUS"
    assert ds.PatientID.startswith("1.2.826.0.1.")
    assert ds.PatientIdentityRemoved == "YES"
    assert "UID remapping" in ds.DeidentificationMethod
    assert "PatientName" not in ds
    assert "InstitutionName" not in ds
    assert "AccessionNumber" not in ds

    # Verify image preservation
    # Verify image preservation
    image = ds.pixel_array
    original_image = original_ds.pixel_array

    assert image.shape == original_image.shape

    # Verify exact pixel values are preserved
    assert np.array_equal(image, original_image)

    # Verify UID preservation and replacement
    assert ds.SOPClassUID == original_sop_class_uid

    assert (
        ds.file_meta.TransferSyntaxUID
        == original_transfer_syntax_uid
    )

    assert ds.SOPInstanceUID != original_sop_instance_uid

    assert (
        ds.file_meta.MediaStorageSOPInstanceUID
        == ds.SOPInstanceUID
    )
def test_nested_deidentification():

    # Create sample DICOM dataset
    ds = Dataset()

    ds.PatientName = "TEST^PATIENT"
    ds.PatientID = "TEST123"
    ds.SOPClassUID = "1.2.840.10008.5.1.4.1.1.1"
    ds.SOPInstanceUID = "1.2.3.4.5.6.7"

    # Create nested sequence
    nested_item = Dataset()
    nested_item.PatientName = "NESTED^PATIENT"
    nested_item.PatientID = "NESTED123"

    inner_sequence = Sequence([nested_item])

    outer_item = Dataset()
    outer_item.add_new(
        (0x0008, 0x1115),
        "SQ",
        inner_sequence
    )

    ds.add_new(
        (0x0008, 0x1115),
        "SQ",
        Sequence([outer_item])
    )

    # Perform de-identification
    cleaned_ds = remove_patient_metadata(ds)

    # Verify top-level identifiers
    assert "PatientName" not in cleaned_ds
    assert cleaned_ds.PatientID != "ANONYMOUS"
    assert cleaned_ds.PatientID.startswith("1.2.826.0.1.")

    # Navigate into nested sequence
    nested_patient = (
        cleaned_ds[(0x0008, 0x1115)]
        .value[0][(0x0008, 0x1115)]
        .value[0]
    )

    # Verify nested identifiers
    assert "PatientName" not in nested_patient
    assert "PatientID" not in nested_patient

def test_private_tag_removal():

    # Create a sample DICOM dataset
    ds = Dataset()

    ds.PatientName = "TEST^PATIENT"
    ds.PatientID = "TEST123"

    # Add a private creator element
    ds.add_new((0x0011, 0x0010), "LO", "TEST_PRIVATE")

    # Add a private data element
    ds.add_new((0x0011, 0x1001), "LO", "PRIVATE_INFORMATION")

    # Perform de-identification
    cleaned_ds = remove_patient_metadata(ds)

    # Verify private tags are removed
    assert (0x0011, 0x0010) not in cleaned_ds
    assert (0x0011, 0x1001) not in cleaned_ds

def test_nested_private_tag_removal():

    ds = Dataset()

    nested_item = Dataset()

    nested_item.add_new(
        (0x0011, 0x0010),
        "LO",
        "NESTED_PRIVATE"
    )

    nested_item.add_new(
        (0x0011, 0x1001),
        "LO",
        "NESTED_PRIVATE_DATA"
    )

    ds.add_new(
        (0x0008, 0x1115),
        "SQ",
        Sequence([nested_item])
    )

    cleaned_ds = remove_patient_metadata(ds)

    cleaned_item = cleaned_ds[(0x0008, 0x1115)].value[0]

    assert (0x0011, 0x0010) not in cleaned_item
    assert (0x0011, 0x1001) not in cleaned_item

def test_burned_text_detection():

    dicom_path = backend_path / "gdcm-CR-MONO1-10-chest.dcm"

    result = detect_burned_text(str(dicom_path))

    # Verify successful OCR execution
    assert result["status"] == "SUCCESS"

    # OCR must always require privacy review
    assert result["review_required"] is True

    # Verify the expected output structure
    assert isinstance(result["detected_text"], list)
    assert "burned_in_annotation" in result
    assert result["error"] is None
def test_synthetic_burned_text_detection(tmp_path):

    # Create blank synthetic image
    image = np.full((512, 512), 255, dtype=np.uint8)

    # Add artificial identifying text
    cv2.putText(
        image, "PATIENT: TEST PERSON",
        (35, 160),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.1, 0, 3
    )

    cv2.putText(
        image, "ID: TEST123",
        (35, 240),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.1, 0, 3
    )

    # Create DICOM file metadata
    file_meta = FileMetaDataset()

    file_meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    file_meta.ImplementationClassUID = generate_uid()

    # Create synthetic DICOM
    output_path = tmp_path / "synthetic_burned_text.dcm"

    ds = FileDataset(
        str(output_path),
        {},
        file_meta=file_meta,
        preamble=b"\0" * 128
    )

    ds.SOPClassUID = SecondaryCaptureImageStorage
    ds.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
    ds.StudyInstanceUID = generate_uid()
    ds.SeriesInstanceUID = generate_uid()

    ds.Modality = "OT"
    ds.PatientName = "SYNTHETIC"
    ds.PatientID = "SYNTHETIC123"

    ds.Rows = 512
    ds.Columns = 512
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 8
    ds.BitsStored = 8
    ds.HighBit = 7
    ds.PixelRepresentation = 0

    ds.BurnedInAnnotation = "YES"
    ds.PixelData = image.tobytes()

    ds.save_as(output_path, enforce_file_format=True)

    # Run OCR
    result = detect_burned_text(str(output_path))

    # Verify OCR result
    assert result is not None
    assert result["status"] == "SUCCESS"
    assert result["burned_in_annotation"] == "YES"
    assert result["review_required"] is True

    detected_words = [
        item["text"].upper()
        for item in result["detected_text"]
    ]

    assert "PATIENT:" in detected_words
    assert "TEST123" in detected_words

def test_negative_burned_text_detection(tmp_path):

    # Create smooth grayscale image without text
    image = np.tile(
        np.linspace(20, 230, 512, dtype=np.uint8),
        (512, 1)
    )

    # Create DICOM metadata
    file_meta = FileMetaDataset()

    file_meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    file_meta.ImplementationClassUID = generate_uid()

    # Create DICOM dataset
    output_path = tmp_path / "synthetic_no_text.dcm"

    ds = FileDataset(
        str(output_path),
        {},
        file_meta=file_meta,
        preamble=b"\0" * 128
    )

    ds.SOPClassUID = SecondaryCaptureImageStorage
    ds.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
    ds.StudyInstanceUID = generate_uid()
    ds.SeriesInstanceUID = generate_uid()

    ds.Modality = "OT"
    ds.Rows = 512
    ds.Columns = 512
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 8
    ds.BitsStored = 8
    ds.HighBit = 7
    ds.PixelRepresentation = 0

    ds.WindowCenter = 125
    ds.WindowWidth = 256
    ds.BurnedInAnnotation = "NO"

    ds.PixelData = image.tobytes()

    ds.save_as(output_path, enforce_file_format=True)

    # Run OCR
    result = detect_burned_text(str(output_path))

    # Verify results
    assert result is not None
    assert result["status"] == "SUCCESS"
    assert result["burned_in_annotation"] == "NO"
    assert len(result["detected_text"]) == 0
    assert result["review_required"] is True

def test_burned_text_ocr_error_handling():

    # Use the real chest DICOM sample
    dicom_path = (
        backend_path / "gdcm-CR-MONO1-10-chest.dcm"
    )

    # Simulate OCR engine failure
    with patch(
        "dicom_module.deidentification.detect_burned_text.pytesseract.image_to_data",
        side_effect=RuntimeError("Simulated OCR engine failure")
    ):
        result = detect_burned_text(str(dicom_path))

    # Verify fail-closed behaviour
    assert result is not None
    assert result["status"] == "ERROR"
    assert result["review_required"] is True
    assert result["burned_in_annotation"] == "UNKNOWN"
    assert result["error"] == "Simulated OCR engine failure"
def test_dicom_image_preprocessing():

    dicom_path = backend_path / "gdcm-CR-MONO1-10-chest.dcm"

    # 1. Extract pixel data
    ds, image = extract_pixel_data(dicom_path)

    assert ds is not None
    assert image is not None
    assert image.ndim == 2

    # 2. Apply rescaling
    rescaled_image = apply_rescale(ds, image)

    assert rescaled_image.shape == image.shape
    assert rescaled_image.dtype == np.float32

    # 3. Apply VOI LUT / windowing
    voi_image = apply_voi_window(ds, rescaled_image)

    assert voi_image.shape == image.shape
    assert np.isfinite(voi_image).all()

    # 4. Handle photometric interpretation
    final_image = handle_photometric(ds, voi_image)

    assert final_image.shape == image.shape
    assert final_image.dtype == np.float32

    # 5. Normalize image
    normalized_image = normalize_image(final_image)

    assert normalized_image.shape == image.shape
    assert normalized_image.min() >= 0
    assert normalized_image.max() <= 1

    # 6. Resize image
    resized_image = resize_image(normalized_image, (224, 224))

    assert resized_image.shape == (224, 224)
    assert resized_image.dtype == np.float32
    assert np.isfinite(resized_image).all()
def test_combined_image_quality_metrics():

    # Create reproducible synthetic grayscale image
    image = np.random.default_rng(42).random(
        (100, 100)
    ).astype(np.float32)

    # Calculate image-quality measurements
    results = calculate_image_quality_metrics(image)

    # Verify all measurements are returned
    assert "blur_score" in results
    assert "noise_score" in results
    assert "contrast" in results

    # Verify measurements are valid
    assert np.isfinite(results["blur_score"])
    assert np.isfinite(results["noise_score"])

    assert "lower_percentile" in results["contrast"]
    assert "upper_percentile" in results["contrast"]
    assert "intensity_range" in results["contrast"]
    assert "mean_intensity" in results["contrast"]
def test_dicom_upload(tmp_path):

    # Create a synthetic grayscale image
    image = np.zeros((64, 64), dtype=np.uint8)
    image[10:50, 10:50] = 150

    # Create DICOM file metadata
    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

    # Create synthetic DICOM dataset
    dicom_path = tmp_path / "upload_test.dcm"

    ds = FileDataset(
        str(dicom_path),
        {},
        file_meta=file_meta,
        preamble=b"\0" * 128
    )

    ds.SOPClassUID = SecondaryCaptureImageStorage
    ds.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
    ds.StudyInstanceUID = generate_uid()
    ds.SeriesInstanceUID = generate_uid()

    ds.Modality = "OT"
    ds.Rows = 64
    ds.Columns = 64
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 8
    ds.BitsStored = 8
    ds.HighBit = 7
    ds.PixelRepresentation = 0
    ds.PixelData = image.tobytes()

    ds.save_as(dicom_path, enforce_file_format=True)

    # Prepare the synthetic file for upload
    upload_file = UploadFile(
        filename="upload_test.dcm",
        file=BytesIO(dicom_path.read_bytes())
    )

    # Execute upload function
    result = asyncio.run(upload_dicom(upload_file))

    # Verify upload response
    assert result["status"] == "SUCCESS"
    assert result["filename"] == "upload_test.dcm"
    assert result["modality"] == "OT"
    assert result["rows"] == 64
    assert result["columns"] == 64
    assert result["image_shape"] == [64, 64]
    assert result["pspnet_coverage"]["status"] == "FAIL"
    assert result["quality_decision"]["overall_status"] == "FAIL"
    assert result["quality_decision"]["continue_to_analysis"] is False
    assert result["burned_text_detection"]["review_required"] is True

def test_dicom_upload_pspnet_integration():

    dicom_path = backend_path / "gdcm-CR-MONO1-10-chest.dcm"

    upload_file = UploadFile(
        filename="chest_test.dcm",
        file=BytesIO(dicom_path.read_bytes())
    )

    fake_coverage = {
        "left_lung": {"boundary_contact": {
            "top": False, "bottom": False,
            "left": False, "right": False
        }},
        "right_lung": {"boundary_contact": {
            "top": False, "bottom": False,
            "left": False, "right": False
        }},
        "heart": {"boundary_contact": {
            "top": False, "bottom": False,
            "left": False, "right": False
        }}
    }

    fake_decision = {
        "status": "PASS",
        "reasons": [],
        "lower_lung_edge_visible": True,
        "continue_to_analysis": True
    }

    with patch(
    "dicom_module.upload.assess_pspnet_coverage",
    return_value={
        "coverage": fake_coverage,
        "masks": {
            "left_lung": np.zeros((440, 440), dtype=bool),
            "right_lung": np.zeros((440, 440), dtype=bool),
            "heart": np.zeros((440, 440), dtype=bool)
        }
    }
) as mock_pspnet:

        with patch(
            "dicom_module.upload.evaluate_coverage_decision",
            return_value=fake_decision
        ):

            result = asyncio.run(upload_dicom(upload_file))

    # PSPNet must have been called.
    mock_pspnet.assert_called_once()

    # Verify upload processing.
    assert result["status"] == "SUCCESS"

    # Verify PSPNet integration.
    assert result["pspnet_coverage"]["status"] == "PASS"

    # Verify unified quality gate.
    assert result["quality_decision"]["overall_status"] == "PASS"
    assert result["quality_decision"]["continue_to_analysis"] is True

    # OCR must still require privacy review.
    assert result["burned_text_detection"]["review_required"] is True

def test_dicom_upload_rejects_invalid_extension():

    upload_file = UploadFile(
        filename="test_image.png",
        file=BytesIO(b"not a DICOM file")
    )

    with pytest.raises(HTTPException) as error:
        asyncio.run(upload_dicom(upload_file))

    assert error.value.status_code == 400
    assert error.value.detail == "Only DICOM (.dcm) files are accepted"
def test_dicom_upload_rejects_empty_file():

    upload_file = UploadFile(
        filename="empty.dcm",
        file=BytesIO(b"")
    )

    with pytest.raises(HTTPException) as error:
        asyncio.run(upload_dicom(upload_file))

    assert error.value.status_code == 400
    assert error.value.detail == "Uploaded file is empty"

def test_metadata_decision_integration():

    # Test 1: Valid DICOM metadata
    ds1 = Dataset()
    ds1.Modality = "CR"
    ds1.BodyPartExamined = "CHEST"
    ds1.ViewPosition = "PA"
    ds1.PixelData = b"FAKE_PIXEL_DATA"

    result1 = evaluate_dicom_quality(ds1)

    assert result1["decision"]["overall_status"] == "PASS"
    assert result1["decision"]["continue_to_analysis"] is True

    # Test 2: Wrong body part
    ds2 = Dataset()
    ds2.Modality = "CR"
    ds2.BodyPartExamined = "KNEE"
    ds2.ViewPosition = "PA"
    ds2.PixelData = b"FAKE_PIXEL_DATA"

    result2 = evaluate_dicom_quality(ds2)

    assert result2["decision"]["overall_status"] == "FAIL"
    assert result2["decision"]["continue_to_analysis"] is False

    # Test 3: Missing pixel data
    ds3 = Dataset()
    ds3.Modality = "DX"
    ds3.BodyPartExamined = "CHEST"
    ds3.ViewPosition = "AP"

    result3 = evaluate_dicom_quality(ds3)

    assert result3["decision"]["overall_status"] == "FAIL"
    assert result3["decision"]["continue_to_analysis"] is False

    # Test 4: Metadata PASS with image quality WARN
    ds4 = Dataset()
    ds4.Modality = "CR"
    ds4.BodyPartExamined = "CHEST"
    ds4.ViewPosition = "PA"
    ds4.PixelData = b"FAKE_PIXEL_DATA"

    image_results = {
        "blur": {
            "status": "WARN",
            "reason": "Image sharpness requires review"
        },
        "noise": {
            "status": "PASS",
            "reason": "Noise check passed"
        }
    }

    result4 = evaluate_dicom_quality(ds4, image_results)

    assert result4["decision"]["overall_status"] == "WARN"
    assert result4["decision"]["routing_status"] == "HUMAN_REVIEW_REQUIRED"
    assert result4["decision"]["continue_to_analysis"] is False
def test_validate_chest_dicom_for_masking():

    dicom_path = backend_path / "gdcm-CR-MONO1-10-chest.dcm"

    ds = pydicom.dcmread(str(dicom_path))

    image = validate_dicom_for_masking(ds)

    assert image.shape == (440, 440)
    assert image.dtype == np.uint16


def test_validate_ocr_text_regions():

    regions = [
        {
            "left": 20,
            "top": 30,
            "width": 100,
            "height": 25
        }
    ]

    result = validate_text_regions(regions, 512, 512)

    assert len(result) == 1
    assert result[0]["left"] == 20


def test_masking_requires_human_review(tmp_path):

    dicom_path = backend_path / "gdcm-CR-MONO1-10-chest.dcm"

    output_path = tmp_path / "redacted_chest.dcm"

    ocr_result = {
        "status": "SUCCESS",
        "detected_text": [
            {
                "text": "TEST123",
                "left": 20,
                "top": 30,
                "width": 100,
                "height": 25,
                "confidence": 95
            }
        ]
    }

    result = mask_burned_text(
        dicom_path,
        output_path,
        ocr_result
    )

    assert result["status"] == "HUMAN_REVIEW_REQUIRED"
    assert result["human_review_required"] is True
    assert result["output_file"] is None

    # Original image must remain untouched.
    assert dicom_path.exists()

    # No redacted image should be generated without approval.
    assert not output_path.exists()

def test_validate_chest_dicom_for_masking():

    dicom_path = backend_path / "gdcm-CR-MONO1-10-chest.dcm"

    ds = pydicom.dcmread(str(dicom_path))

    image = validate_dicom_for_masking(ds)

    assert image.shape == (440, 440)
    assert image.dtype == np.uint16


def test_validate_ocr_text_regions():

    regions = [
        {
            "left": 20,
            "top": 30,
            "width": 100,
            "height": 25
        }
    ]

    result = validate_text_regions(regions, 512, 512)

    assert len(result) == 1
    assert result[0]["left"] == 20


def test_masking_requires_human_review(tmp_path):

    dicom_path = backend_path / "gdcm-CR-MONO1-10-chest.dcm"

    output_path = tmp_path / "redacted_chest.dcm"

    ocr_result = {
        "status": "SUCCESS",
        "detected_text": [
            {
                "text": "TEST123",
                "left": 20,
                "top": 30,
                "width": 100,
                "height": 25,
                "confidence": 95
            }
        ]
    }

    result = mask_burned_text(
        dicom_path,
        output_path,
        ocr_result
    )

    assert result["status"] == "HUMAN_REVIEW_REQUIRED"
    assert result["human_review_required"] is True
    assert result["output_file"] is None

    # Original image must remain untouched.
    assert dicom_path.exists()

    # No redacted image should be generated without approval.
    assert not output_path.exists()
