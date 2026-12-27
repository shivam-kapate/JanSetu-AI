from typing import Optional

from fastapi import APIRouter, Depends, Query
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import Category, Department, GrievanceHistory
from app.schemas import CategoryOut, DepartmentOut, GrievanceHistoryOut


router = APIRouter(prefix="/api", tags=["data"])


@router.get("/categories", response_model=list[CategoryOut])
def list_categories(db: Session = Depends(get_db)) -> list[CategoryOut]:
    rows = db.query(Category).order_by(Category.category_id.asc()).all()
    return [CategoryOut.model_validate(r) for r in rows]


@router.get("/departments", response_model=list[DepartmentOut])
def list_departments(db: Session = Depends(get_db)) -> list[DepartmentOut]:
    rows = db.query(Department).order_by(Department.department_id.asc()).all()
    return [DepartmentOut.model_validate(r) for r in rows]


@router.get("/grievances/history", response_model=list[GrievanceHistoryOut])
def list_grievance_history(
    category_id: Optional[str] = Query(default=None),
    taluka: Optional[str] = Query(default=None),
    limit: int = Query(default=50, ge=1, le=800),
    db: Session = Depends(get_db),
) -> list[GrievanceHistoryOut]:
    q = db.query(GrievanceHistory)
    if category_id:
        q = q.filter(GrievanceHistory.category_id == category_id)
    if taluka:
        q = q.filter(func.lower(GrievanceHistory.broad_location_taluka) == taluka.strip().lower())
    rows = q.order_by(GrievanceHistory.grievance_id.asc()).limit(limit).all()
    return [GrievanceHistoryOut.model_validate(r) for r in rows]
