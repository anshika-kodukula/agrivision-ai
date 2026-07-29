import datetime as dt
from typing import List, Optional

from pydantic import BaseModel, EmailStr, ConfigDict, Field


# ---------- Auth ----------

class UserCreate(BaseModel):
    full_name: str = Field(min_length=2, max_length=120)
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)


class UserLogin(BaseModel):
    email: EmailStr
    password: str


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    full_name: str
    email: EmailStr
    created_at: dt.datetime


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserOut


# ---------- Prediction ----------

class TopPrediction(BaseModel):
    class_name: str
    label: str
    confidence: float


class PredictionResult(BaseModel):
    class_name: str
    crop: str
    disease: str
    is_healthy: bool
    confidence: float
    severity: str
    symptoms: List[str]
    causes: List[str]
    treatment: List[str]
    prevention: List[str]
    top_predictions: List[TopPrediction]


# ---------- Diagnosis history ----------

class DiagnosisOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    image_filename: str
    image_path: str
    crop: str
    disease: str
    class_name: str
    is_healthy: bool
    confidence: float
    severity: str
    symptoms: Optional[str] = None
    causes: Optional[str] = None
    treatment: Optional[str] = None
    prevention: Optional[str] = None
    created_at: dt.datetime


class DiagnosisListOut(BaseModel):
    total: int
    items: List[DiagnosisOut]
