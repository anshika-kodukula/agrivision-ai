from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session
from sqlalchemy import desc
import io

from app.database import get_db
from app.deps import get_current_user
from app import models, schemas
from app.pdf.report_generator import build_diagnosis_pdf

router = APIRouter(prefix="/api/history", tags=["history"])


@router.get("", response_model=schemas.DiagnosisListOut)
def list_history(
    skip: int = 0,
    limit: int = 20,
    db: Session = Depends(get_db),
    current_user: models.User = Depends(get_current_user),
):
    query = db.query(models.Diagnosis).filter(models.Diagnosis.user_id == current_user.id)
    total = query.count()
    items = query.order_by(desc(models.Diagnosis.created_at)).offset(skip).limit(limit).all()
    return schemas.DiagnosisListOut(total=total, items=items)


@router.get("/{diagnosis_id}", response_model=schemas.DiagnosisOut)
def get_diagnosis(
    diagnosis_id: int,
    db: Session = Depends(get_db),
    current_user: models.User = Depends(get_current_user),
):
    diagnosis = (
        db.query(models.Diagnosis)
        .filter(models.Diagnosis.id == diagnosis_id, models.Diagnosis.user_id == current_user.id)
        .first()
    )
    if not diagnosis:
        raise HTTPException(status_code=404, detail="Diagnosis not found.")
    return diagnosis


@router.delete("/{diagnosis_id}", status_code=204)
def delete_diagnosis(
    diagnosis_id: int,
    db: Session = Depends(get_db),
    current_user: models.User = Depends(get_current_user),
):
    diagnosis = (
        db.query(models.Diagnosis)
        .filter(models.Diagnosis.id == diagnosis_id, models.Diagnosis.user_id == current_user.id)
        .first()
    )
    if not diagnosis:
        raise HTTPException(status_code=404, detail="Diagnosis not found.")
    db.delete(diagnosis)
    db.commit()
    return None


@router.get("/{diagnosis_id}/report")
def download_report(
    diagnosis_id: int,
    db: Session = Depends(get_db),
    current_user: models.User = Depends(get_current_user),
):
    diagnosis = (
        db.query(models.Diagnosis)
        .filter(models.Diagnosis.id == diagnosis_id, models.Diagnosis.user_id == current_user.id)
        .first()
    )
    if not diagnosis:
        raise HTTPException(status_code=404, detail="Diagnosis not found.")

    pdf_bytes = build_diagnosis_pdf(
        user_name=current_user.full_name,
        crop=diagnosis.crop,
        disease=diagnosis.disease,
        confidence=diagnosis.confidence,
        severity=diagnosis.severity,
        symptoms=(diagnosis.symptoms or "").split("\n"),
        causes=(diagnosis.causes or "").split("\n"),
        treatment=(diagnosis.treatment or "").split("\n"),
        prevention=(diagnosis.prevention or "").split("\n"),
        created_at=diagnosis.created_at.strftime("%B %d, %Y %H:%M"),
        image_path=diagnosis.image_path,
    )
    filename = f"AgriVision_Report_{diagnosis.disease.replace(' ', '_')}_{diagnosis.id}.pdf"
    return StreamingResponse(
        io.BytesIO(pdf_bytes),
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
