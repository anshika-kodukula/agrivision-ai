import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.config import settings
from app.database import Base, engine
from app.ml.model_loader import load_model
from app.routers import auth, predict, history

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("agrivision")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Create DB tables if they don't exist yet (use Alembic migrations in prod)
    Base.metadata.create_all(bind=engine)
    # Warm-load the TensorFlow model so the first request isn't slow
    load_model()
    logger.info("AgriVision AI backend started (%s)", settings.ENVIRONMENT)
    yield
    logger.info("AgriVision AI backend shutting down")


app = FastAPI(
    title=settings.APP_NAME,
    description="AI-powered plant disease diagnosis API (PlantVillage, 38 classes).",
    version="1.0.0",
    lifespan=lifespan,
)

origins = [settings.FRONTEND_ORIGIN, "http://localhost:5173", "http://127.0.0.1:5173"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/uploads", StaticFiles(directory="uploads", check_dir=False), name="uploads")

app.include_router(auth.router)
app.include_router(predict.router)
app.include_router(history.router)


@app.get("/")
def root():
    return {
        "app": settings.APP_NAME,
        "status": "running",
        "docs": "/docs",
    }
