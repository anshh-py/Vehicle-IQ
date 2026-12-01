from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.schemas.pricing import SellerType, TransmissionType


class WorkflowVehicleInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    odometer_km: int | None = Field(default=None, ge=0, le=2_000_000)
    seller_type: SellerType | None = None
    transmission: TransmissionType | None = None
    mileage_kmpl: float | None = Field(default=None, gt=0, le=100)
    max_power_bhp: float | None = Field(default=None, gt=0, le=2_000)


class AssessmentWorkflowRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    image_ids: list[UUID] = Field(min_length=1, max_length=10)
    vehicle: WorkflowVehicleInput | None = None
    # OCR auto-runs on every uploaded image during the workflow. This optional
    # field is accepted for backwards compatibility with earlier clients; when
    # provided it must be one of the uploaded image_ids.
    ocr_image_id: UUID | None = None

    @model_validator(mode="after")
    def image_ids_must_be_unique(self) -> "AssessmentWorkflowRequest":
        if len(set(self.image_ids)) != len(self.image_ids):
            raise ValueError("image_ids must not contain duplicates")
        if self.ocr_image_id is not None and self.ocr_image_id not in self.image_ids:
            raise ValueError("ocr_image_id must be one of the uploaded image_ids")
        return self


class WorkflowStageError(BaseModel):
    image_id: UUID | None = None
    code: str
    detail: str


class WorkflowStageResult(BaseModel):
    status: Literal[
        "available",
        "partial",
        "unavailable",
        "failed",
        "skipped",
        "completed_with_findings",
        "completed_no_findings",
    ]
    result: Any | None = None
    errors: list[WorkflowStageError] = Field(default_factory=list)


class AssessmentWorkflowResponse(BaseModel):
    assessment_id: UUID
    status: Literal["completed", "partial", "failed"]
    stages: dict[str, WorkflowStageResult]
