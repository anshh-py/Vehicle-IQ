from __future__ import annotations

import hashlib
from typing import Annotated
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, File, Form, HTTPException, Response, UploadFile, status
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.models import UploadedImage, VehicleAssessment
from app.db.session import get_db
from app.images.validation import InvalidImageError, inspect_image
from app.images.classification import (
    IMAGE_TYPES,
    attach_image_dimensions,
    classify_image,
    store_classification,
)
from app.schemas.images import UploadedImageResponse
from app.storage.images import ImageContentUnavailable, read_image_content


router = APIRouter(prefix="/api/v1/assessments/{assessment_id}/images", tags=["assessment images"])

HTTP_413_CONTENT_TOO_LARGE = getattr(status, "HTTP_413_CONTENT_TOO_LARGE", 413)
HTTP_422_UNPROCESSABLE_CONTENT = getattr(status, "HTTP_422_UNPROCESSABLE_CONTENT", 422)


def get_image_upload_limit() -> int:
    return settings.max_image_upload_bytes


def _safe_original_filename(filename: str | None, extension: str) -> str:
    basename = (filename or "").replace("\\", "/").rsplit("/", 1)[-1]
    safe_name = "".join(char for char in basename if char.isprintable() and char not in "\r\n\t").strip()
    return (safe_name or f"upload.{extension}")[:255]


def _image_response(image: UploadedImage) -> UploadedImageResponse:
    response = UploadedImageResponse.model_validate(image)
    decision = (image.image_metadata or {}).get("damage_eligibility")
    if isinstance(decision, dict):
        return response.model_copy(update={
            "image_type": decision.get("image_type"),
            "classification_source": decision.get("classification_source"),
            "damage_eligible": decision.get("damage_eligible"),
            "damage_rejection_reason": decision.get("damage_rejection_reason"),
        })
    return response


@router.post("", response_model=UploadedImageResponse, status_code=status.HTTP_201_CREATED)
def upload_assessment_image(
    assessment_id: UUID,
    file: Annotated[UploadFile, File(...)],
    image_type: Annotated[str | None, Form()] = None,
    db: Session = Depends(get_db),
    max_bytes: int = Depends(get_image_upload_limit),
) -> UploadedImageResponse:
    try:
        assessment = db.get(VehicleAssessment, assessment_id)
    except SQLAlchemyError:
        raise HTTPException(status_code=500, detail="Unable to retrieve assessment.") from None
    if assessment is None:
        raise HTTPException(status_code=404, detail="Assessment not found.")

    try:
        content = file.file.read(max_bytes + 1)
    except OSError:
        raise HTTPException(status_code=400, detail="Unable to read uploaded image.") from None
    if len(content) > max_bytes:
        raise HTTPException(
            status_code=HTTP_413_CONTENT_TOO_LARGE,
            detail=f"Image exceeds the {max_bytes}-byte upload limit.",
        )
    if not content:
        raise HTTPException(
            status_code=HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Upload must contain a valid JPEG, PNG, or WebP image.",
        )

    try:
        extension, content_type = inspect_image(content)
    except InvalidImageError:
        raise HTTPException(
            status_code=HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Upload must contain a valid JPEG, PNG, or WebP image.",
        ) from None
    if image_type is not None and image_type not in IMAGE_TYPES:
        raise HTTPException(status_code=422, detail="Unsupported image category.")
    filename = _safe_original_filename(file.filename, extension)
    digest = hashlib.sha256(content).hexdigest()

    try:
        # Idempotent upload: if the identical image content was already uploaded
        # for this assessment, return the existing record instead of creating a
        # duplicate row (which previously inflated report photo counts).
        existing_image = db.scalar(
            select(UploadedImage).where(
                UploadedImage.assessment_id == assessment.id,
                UploadedImage.sha256 == digest,
            )
        )
        if existing_image is not None:
            db.refresh(existing_image)
            return _image_response(existing_image)

        image = UploadedImage(
            assessment_id=assessment.id,
            storage_provider="postgresql",
            storage_bucket="vehicle-images",
            object_key=uuid4().hex,
            content=content,
            original_filename=filename,
            content_type=content_type,
            byte_size=len(content),
            sha256=digest,
            captured_at=None,
        )
        attach_image_dimensions(image, content)
        if image_type is not None:
            store_classification(
                image,
                classify_image(content=content, selected_type=image_type),
            )
        db.add(image)
        db.flush()
        db.refresh(image)
        response = _image_response(image)
        db.commit()
    except SQLAlchemyError:
        db.rollback()
        raise HTTPException(status_code=500, detail="Unable to save uploaded image.") from None
    return response


@router.get("", response_model=list[UploadedImageResponse])
def list_assessment_images(assessment_id: UUID, db: Session = Depends(get_db)) -> list[UploadedImageResponse]:
    try:
        assessment = db.get(VehicleAssessment, assessment_id)
        if assessment is None:
            raise HTTPException(status_code=404, detail="Assessment not found.")
        images = db.scalars(
            select(UploadedImage)
            .where(UploadedImage.assessment_id == assessment_id)
            .order_by(UploadedImage.uploaded_at.desc(), UploadedImage.id.desc())
        ).all()
    except HTTPException:
        raise
    except SQLAlchemyError:
        raise HTTPException(status_code=500, detail="Unable to list assessment images.") from None
    return [_image_response(image) for image in images]


@router.get("/{image_id}/content")
def get_assessment_image_content(
    assessment_id: UUID,
    image_id: UUID,
    db: Session = Depends(get_db),
    max_bytes: int = Depends(get_image_upload_limit),
) -> Response:
    """Serve one previously validated image for its owning assessment only."""
    try:
        image = db.scalar(
            select(UploadedImage).where(
                UploadedImage.id == image_id,
                UploadedImage.assessment_id == assessment_id,
            )
        )
    except SQLAlchemyError:
        raise HTTPException(status_code=500, detail="Unable to retrieve image content.") from None
    if image is None:
        raise HTTPException(status_code=404, detail="Image content not found.")

    if image.byte_size is not None and image.byte_size > max_bytes:
        raise HTTPException(status_code=404, detail="Image content not found.")
    if image.content_type not in {"image/jpeg", "image/png", "image/webp"}:
        raise HTTPException(status_code=404, detail="Image content not found.")
    try:
        content = read_image_content(image)
    except ImageContentUnavailable:
        raise HTTPException(status_code=404, detail="Image content not found.") from None
    except SQLAlchemyError:
        raise HTTPException(status_code=500, detail="Unable to retrieve image content.") from None
    if len(content) > max_bytes or (image.byte_size is not None and len(content) != image.byte_size):
        raise HTTPException(status_code=404, detail="Image content not found.")

    return Response(
        content=content,
        media_type=image.content_type,
        headers={
            "Cache-Control": "private, no-store",
            "X-Content-Type-Options": "nosniff",
            "Content-Disposition": "inline",
        },
    )
