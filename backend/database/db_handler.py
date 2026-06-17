from sqlalchemy import create_engine, desc
from sqlalchemy.orm import sessionmaker, Session
from .models import Base, ImageRecord, FacialFeature, ProcessingLog
from datetime import datetime
import json
import os

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "database", "iub_validator.db")
DATABASE_URL = f"sqlite:///{os.path.abspath(DB_PATH)}"

engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def init_db():
    """Create all tables if they don't exist."""
    Base.metadata.create_all(bind=engine)


def get_db():
    """Dependency for FastAPI routes."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# ── Image Records ──────────────────────────────────────────────────────────────

def create_image_record(db: Session, original_filename: str, original_path: str) -> ImageRecord:
    record = ImageRecord(
        original_filename=original_filename,
        original_image_path=original_path,
        status="processing",
        upload_timestamp=datetime.utcnow(),
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return record


def update_image_record(
    db: Session,
    record_id: int,
    status: str,
    processed_path: str = None,
    rejection_reason: str = None,
) -> ImageRecord:
    record = db.query(ImageRecord).filter(ImageRecord.id == record_id).first()
    if record:
        record.status = status
        if processed_path:
            record.processed_image_path = processed_path
        if rejection_reason:
            record.rejection_reason = rejection_reason
        db.commit()
        db.refresh(record)
    return record


def get_all_records(db: Session, limit: int = 100):
    return (
        db.query(ImageRecord)
        .order_by(desc(ImageRecord.upload_timestamp))
        .limit(limit)
        .all()
    )


def get_record_by_id(db: Session, record_id: int):
    return db.query(ImageRecord).filter(ImageRecord.id == record_id).first()


# ── Facial Features ────────────────────────────────────────────────────────────

def save_facial_features(db: Session, record_id: int, features: dict) -> FacialFeature:
    existing = db.query(FacialFeature).filter(FacialFeature.image_record_id == record_id).first()
    if existing:
        for k, v in features.items():
            setattr(existing, k, v)
        db.commit()
        db.refresh(existing)
        return existing

    ff = FacialFeature(
        image_record_id=record_id,
        detected_gender=features.get("detected_gender"),
        gender_confidence=features.get("gender_confidence"),
        face_confidence=features.get("face_confidence"),
        face_width=features.get("face_width"),
        face_height=features.get("face_height"),
        eye_distance=features.get("eye_distance"),
        dominant_emotion=features.get("dominant_emotion"),
        estimated_age=features.get("estimated_age"),
        face_embedding=json.dumps(features.get("face_embedding", [])),
        landmarks_json=json.dumps(features.get("landmarks", {})),
        threshold_status=features.get("threshold_status"),
    )
    db.add(ff)
    db.commit()
    db.refresh(ff)
    return ff


def get_facial_features(db: Session, record_id: int):
    return db.query(FacialFeature).filter(FacialFeature.image_record_id == record_id).first()


# ── Processing Logs ────────────────────────────────────────────────────────────

def add_log(
    db: Session,
    record_id: int,
    step: str,
    result: str,
    message: str,
    confidence: float = None,
    duration_ms: float = None,
) -> ProcessingLog:
    log = ProcessingLog(
        image_record_id=record_id,
        step=step,
        result=result,
        message=message,
        confidence=confidence,
        duration_ms=duration_ms,
        timestamp=datetime.utcnow(),
    )
    db.add(log)
    db.commit()
    db.refresh(log)
    return log


def get_logs_for_record(db: Session, record_id: int):
    return (
        db.query(ProcessingLog)
        .filter(ProcessingLog.image_record_id == record_id)
        .order_by(ProcessingLog.timestamp)
        .all()
    )


def get_stats(db: Session) -> dict:
    total     = db.query(ImageRecord).count()
    accepted  = db.query(ImageRecord).filter(ImageRecord.status == "accepted").count()
    corrected = db.query(ImageRecord).filter(ImageRecord.status == "corrected").count()
    rejected  = db.query(ImageRecord).filter(ImageRecord.status == "rejected").count()
    return {
        "total": total,
        "accepted": accepted,
        "corrected": corrected,
        "rejected": rejected,
    }
