import json
import uuid
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from shared.db.models.job import Job, JobStatus
from shared.db.models.report import Report
from shared.db.session import get_async_session

from ..core.storage import storage
from .deps import get_current_user

router = APIRouter()


def _parse_completed_payload(job: Job) -> dict[str, Any] | None:
    """Decode structured result JSON persisted when a worker finishes a job."""
    status_val = getattr(job.status, "value", job.status)
    if status_val != JobStatus.COMPLETED.value or not job.error_message:
        return None
    try:
        parsed = json.loads(job.error_message)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


@router.get("/{job_id}")
async def get_job(
    job_id: uuid.UUID,
    db: AsyncSession = Depends(get_async_session),
    current_user: dict[str, Any] = Depends(get_current_user),
):
    query = select(Job).where(
        Job.id == job_id, Job.user_id == uuid.UUID(current_user["sub"])
    )
    result = await db.execute(query)
    job = result.scalar_one_or_none()

    if not job:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Job not found"
        )

    parsed_result = _parse_completed_payload(job)
    status_val = getattr(job.status, "value", job.status)
    is_completed = status_val == JobStatus.COMPLETED.value

    return {
        "id": job.id,
        "status": job.status,
        "modality": job.modality,
        "file_name": job.file_name,
        "created_at": job.created_at,
        "started_at": getattr(job, "started_at", None),
        "completed_at": getattr(job, "completed_at", None),
        "result": parsed_result,
        "error_message": (
            None if (is_completed and parsed_result is not None) else job.error_message
        ),
    }


@router.get("/{job_id}/artifact")
async def get_job_artifact(
    job_id: uuid.UUID,
    db: AsyncSession = Depends(get_async_session),
    current_user: dict[str, Any] = Depends(get_current_user),
):
    """Fetch the generated visual explanation artifact (e.g. Mel-spectrogram PNG) from MinIO."""
    query = select(Job).where(
        Job.id == job_id, Job.user_id == uuid.UUID(current_user["sub"])
    )
    result = await db.execute(query)
    job = result.scalar_one_or_none()
    if not job:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Job not found"
        )

    status_val = getattr(job.status, "value", job.status)
    if status_val != JobStatus.COMPLETED.value:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Artifact unavailable while job status is '{status_val}'.",
        )

    parsed_result = _parse_completed_payload(job) or {}
    object_key = parsed_result.get("spectrogram_object_key")
    if not object_key:
        rep_res = await db.execute(
            select(Report).where(
                Report.job_id == job.id, Report.minio_object_key.is_not(None)
            )
        )
        report = rep_res.scalar_one_or_none()
        if report is not None:
            object_key = report.minio_object_key

    if not object_key:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No visual explanation artifact recorded for this job.",
        )

    try:
        artifact_bytes = await storage.download_file(object_key)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Failed to download artifact from storage: {exc}",
        )
    return Response(content=artifact_bytes, media_type="image/png")
