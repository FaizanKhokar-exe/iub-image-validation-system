from sqlalchemy import (
    Column, Integer, String, Float, DateTime, ForeignKey, Text, Boolean
)
from sqlalchemy.orm import declarative_base, relationship
from datetime import datetime

Base = declarative_base()


class ImageRecord(Base):
    __tablename__ = "image_records"

    id                   = Column(Integer, primary_key=True, index=True)
    upload_timestamp     = Column(DateTime, default=datetime.utcnow)
    original_filename    = Column(String(255))
    original_image_path  = Column(String(512))
    processed_image_path = Column(String(512), nullable=True)
    status               = Column(String(50))   # accepted | corrected | rejected
    rejection_reason     = Column(Text, nullable=True)

    facial_features = relationship("FacialFeature", back_populates="image_record", uselist=False)
    processing_logs = relationship("ProcessingLog", back_populates="image_record")


class FacialFeature(Base):
    __tablename__ = "facial_features"

    id                   = Column(Integer, primary_key=True, index=True)
    image_record_id      = Column(Integer, ForeignKey("image_records.id"), unique=True)
    detected_gender      = Column(String(20), nullable=True)
    gender_confidence    = Column(Float, nullable=True)
    face_confidence      = Column(Float, nullable=True)
    face_width           = Column(Float, nullable=True)
    face_height          = Column(Float, nullable=True)
    eye_distance         = Column(Float, nullable=True)
    dominant_emotion     = Column(String(50), nullable=True)
    estimated_age        = Column(Float, nullable=True)
    face_embedding       = Column(Text, nullable=True)   # JSON-serialized vector
    landmarks_json       = Column(Text, nullable=True)   # JSON-serialized landmark map
    threshold_status     = Column(String(50), nullable=True)  # pass | cropped | extended | rejected

    image_record = relationship("ImageRecord", back_populates="facial_features")


class ProcessingLog(Base):
    __tablename__ = "processing_logs"

    id              = Column(Integer, primary_key=True, index=True)
    image_record_id = Column(Integer, ForeignKey("image_records.id"))
    step            = Column(String(100))   # human_check | gender | threshold | correction | bg_removal
    result          = Column(String(50))    # pass | fail | corrected | skipped
    message         = Column(Text)
    confidence      = Column(Float, nullable=True)
    timestamp       = Column(DateTime, default=datetime.utcnow)
    duration_ms     = Column(Float, nullable=True)

    image_record = relationship("ImageRecord", back_populates="processing_logs")
