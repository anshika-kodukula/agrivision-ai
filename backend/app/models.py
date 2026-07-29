import datetime as dt

from sqlalchemy import Column, Integer, String, Float, DateTime, ForeignKey, Text
from sqlalchemy.orm import relationship

from app.database import Base


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    full_name = Column(String(120), nullable=False)
    email = Column(String(255), unique=True, index=True, nullable=False)
    hashed_password = Column(String(255), nullable=False)
    created_at = Column(DateTime, default=dt.datetime.utcnow)

    diagnoses = relationship("Diagnosis", back_populates="owner", cascade="all, delete-orphan")


class Diagnosis(Base):
    __tablename__ = "diagnoses"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)

    image_filename = Column(String(255), nullable=False)
    image_path = Column(String(500), nullable=False)

    crop = Column(String(100), nullable=False)
    disease = Column(String(150), nullable=False)
    class_name = Column(String(150), nullable=False)  # raw model label, e.g. Tomato___Late_blight
    is_healthy = Column(Integer, default=0)  # 0/1 boolean
    confidence = Column(Float, nullable=False)
    severity = Column(String(50), nullable=False)

    symptoms = Column(Text, nullable=True)
    causes = Column(Text, nullable=True)
    treatment = Column(Text, nullable=True)
    prevention = Column(Text, nullable=True)

    created_at = Column(DateTime, default=dt.datetime.utcnow)

    owner = relationship("User", back_populates="diagnoses")
