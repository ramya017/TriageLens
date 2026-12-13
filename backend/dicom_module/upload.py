
from pathlib import Path
from tempfile import NamedTemporaryFile

from fastapi import UploadFile, HTTPException

import torchxrayvision as xrv

from dicom_module.dicom_reader import read_dicom
from dicom_module.deidentification.remove_metadata import deidentify_dicom
from dicom_module.deidentification.detect_burned_text import detect_burned_text

from dicom_module.quality_gate.metadata_validation import assess_dicom_metadata
from dicom_module.quality_gate.image_quality_metrics import (
    calculate_image_quality_metrics
)
from dicom_module.quality_gate.pspnet_coverage import (
    assess_pspnet_coverage,
    evaluate_coverage_decision
)
from dicom_module.quality_gate.decision import evaluate_dicom_quality
from dicom_module.quality_gate.ood_contract import validate_ood_result


def is_supported_chest_xray(ds):
    modality = str(getattr(ds, "Modality", "")).upper()
    body_part = str(getattr(ds, "BodyPartExamined", "")).upper()
    view_position = str(getattr(ds, "ViewPosition", "")).upper()

    return (
        modality in {"CR", "DX"}
        and body_part == "CHEST"
        and view_position in {"PA", "AP"}
    )


def evaluate_privacy_review(ocr_result):
    """
    Require human privacy review before downstream analysis.

    OCR cannot guarantee that all burned-in identifying text
    has been detected or removed.
    """

    if not isinstance(ocr_result, dict):
        ocr_result = {}

    detected_text = ocr_result.get("detected_text", [])
    if not isinstance(detected_text, (list, tuple)):
        detected_text = []

    burned_in_annotation = str(
        ocr_result.get("burned_in_annotation", "UNKNOWN")
    ).upper()

    ocr_status = str(
        ocr_result.get("status", "ERROR")
    ).upper()

    detected_text_count = len(detected_text)

    if detected_text_count > 0:
        reason = "OCR detected text. Human privacy review is required."
    elif burned_in_annotation == "YES":
        reason = "DICOM indicates burned-in annotation. Human review is required."
    elif ocr_status != "SUCCESS":
        reason = "OCR could not complete reliably. Human privacy review is required."
    else:
        reason = (
            "OCR did not detect text, but cannot guarantee that "
            "all identifying information is absent. Human review is required."
        )

    return {
        "status": "PENDING_REVIEW",
        "approved": False,
        "approval_required": True,
        "review_required": True,
        "reason": reason,
        "ocr_status": ocr_status,
        "detected_text_count": detected_text_count,
        "burned_in_annotation": burned_in_annotation,
        "continue_to_analysis": False
    }


async def upload_dicom(file: UploadFile):

    if not file.filename or Path(file.filename).suffix.lower() != ".dcm":
        raise HTTPException(
            400,
            detail="Only DICOM (.dcm) files are accepted"
        )

    input_path = None
    deidentified_path = None

    try:
        content = await file.read()

        if not content:
            raise HTTPException(
                400,
                detail="Uploaded file is empty"
            )

        # Save uploaded DICOM temporarily.
        with NamedTemporaryFile(suffix=".dcm", delete=False) as temp_file:
            temp_file.write(content)
            input_path = Path(temp_file.name)

        # Temporary de-identified DICOM output.
        with NamedTemporaryFile(suffix=".dcm", delete=False) as temp_file:
            deidentified_path = Path(temp_file.name)

        # Step 1: De-identification.
        deidentification_success = deidentify_dicom(
            str(input_path),
            str(deidentified_path)
        )

        if not deidentification_success:
            raise HTTPException(
                500,
                detail="DICOM de-identification failed"
            )

        # Step 2: Read de-identified DICOM.
        ds, image = read_dicom(str(deidentified_path))

        if ds is None or image is None:
            raise HTTPException(
                400,
                detail="Invalid DICOM file or unreadable pixel data"
            )

        # Step 3: Calculate image-quality measurements.
        quality_metrics = calculate_image_quality_metrics(image)

        # Step 4: Validate metadata.
        metadata_results = assess_dicom_metadata(ds)

        metadata_has_fail = any(
            str(result.get("status", "")).upper() == "FAIL"
            for result in metadata_results.values()
        )

        # Step 5: Run PSPNet when supported.
        pspnet_results = None

        if is_supported_chest_xray(ds) and not metadata_has_fail:

            try:
                pspnet_image = xrv.utils.read_xray_dcm(
                    str(deidentified_path)
                )

                pspnet_output = assess_pspnet_coverage(
                    pspnet_image,
                    return_masks=True
                )

                coverage_results = pspnet_output["coverage"]

                segmentation_masks = pspnet_output["masks"]

                coverage_decision = evaluate_coverage_decision(
                    coverage_results
                )

                coverage_reasons = coverage_decision.get("reasons", [])

                pspnet_results = {
                    "status": coverage_decision["status"],
                    "reason": (
                        "; ".join(coverage_reasons)
                        if coverage_reasons
                        else "PSPNet coverage assessment completed"
                    ),
                    "coverage": coverage_results,
                    "lower_lung_edge_visible": (
                        coverage_decision.get("lower_lung_edge_visible")
                    ),
                    "continue_to_analysis": (
                        coverage_decision.get("continue_to_analysis", False)
                    )
                }

            except Exception:
                pspnet_results = {
                    "status": "FAIL",
                    "reason": "PSPNet coverage assessment could not be completed",
                    "error": "Segmentation processing failed",
                    "continue_to_analysis": False
                }

        else:
            pspnet_results = {
                "status": "FAIL",
                "reason": (
                    "PSPNet skipped because the DICOM is not a supported "
                    "chest X-ray or metadata validation failed"
                ),
                "continue_to_analysis": False
            }

        # Step 6: Unified technical quality gate.
        image_quality_checks = {
            "pspnet_coverage": {
                "status": pspnet_results["status"],
                "reason": pspnet_results["reason"]
            }
        }

        final_quality_results = evaluate_dicom_quality(
            ds,
            image_quality_results=image_quality_checks
        )

        quality_decision = final_quality_results["decision"]

        # Step 7: Burned-in text detection.
        ocr_result = detect_burned_text(
            str(deidentified_path)
        )

        burned_text_result = {
            "status": str(ocr_result.get("status", "ERROR")),
            "burned_in_annotation": str(
                ocr_result.get("burned_in_annotation", "UNKNOWN")
            ),
            "detected_text_count": len(
                ocr_result.get("detected_text", [])
            ),
            "review_required": True
        }

        # Step 8: Independent privacy-review gate.
        privacy_review = evaluate_privacy_review(ocr_result)


        # Step 9: Final downstream analysis decision.

        technical_quality_passed = (
            quality_decision.get("routing_status") == "PASS"
            and quality_decision.get("continue_to_analysis") is True
        )

        analysis_allowed = (
            technical_quality_passed
            and privacy_review["approved"] is True
        )

        if quality_decision.get("routing_status") == "BLOCKED":
            analysis_reason = "Technical quality checks failed."

        elif quality_decision.get("routing_status") == "HUMAN_REVIEW_REQUIRED":
            analysis_reason = (
                "Technical quality warning requires human review."
            )

        elif not privacy_review["approved"]:
            analysis_reason = (
                "Privacy review is pending approval."
            )

        else:
            analysis_reason = (
                "Technical quality and privacy review approved."
            )

        analysis_decision = {
            "status": "APPROVED" if analysis_allowed else "BLOCKED",
            "technical_quality_passed": technical_quality_passed,
            "quality_routing_status": quality_decision.get(
                "routing_status"
            ),
            "privacy_review_status": privacy_review["status"],
            "privacy_review_approved": privacy_review["approved"],
            "continue_to_analysis": analysis_allowed,
            "reason": analysis_reason
        }

        # Step 10: OOD assessment.
    # Actual OOD detection will be integrated after the DenseNet
    # model and its validated detection method are available.

        ood_result = validate_ood_result({
            "status": "NOT_AVAILABLE",
            "reason": "DenseNet OOD detector is not integrated yet",
            "method": "Not specified",
            "score": None
        })

        # Step 10: Return structured response.
        return {
            "status": "SUCCESS",
            "filename": file.filename,
            "deidentification_status": "SUCCESS",

            "metadata_validation": {
                "status": (
                    "FAIL"
                    if metadata_has_fail
                    else (
                        "WARN"
                        if any(
                            str(result.get("status", "")).upper() == "WARN"
                            for result in metadata_results.values()
                        )
                        else "PASS"
                    )
                ),
                "checks": metadata_results
            },

            "image_quality_metrics": quality_metrics,
            "pspnet_coverage": pspnet_results,

            # Technical quality decision only.
            "quality_decision": quality_decision,
            "ood_assessment": ood_result,

            "burned_text_detection": burned_text_result,

            # Independent human-review requirement.
            "privacy_review": privacy_review,

            # Controls permission for downstream analysis.
            "analysis_decision": analysis_decision,
            "continue_to_analysis": analysis_allowed,

            "modality": str(getattr(ds, "Modality", "Unknown")),
            "rows": int(ds.Rows),
            "columns": int(ds.Columns),
            "image_shape": list(image.shape),

            "message": (
                "DICOM uploaded and processed. "
                "Human privacy review is required before downstream analysis."
            )
        }

    except HTTPException:
        raise

    except Exception:
        raise HTTPException(
            500,
            detail="DICOM processing failed"
        )

    finally:
        if input_path is not None:
            input_path.unlink(missing_ok=True)

        if deidentified_path is not None:
            deidentified_path.unlink(missing_ok=True)
