from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from service.predict import load_models, predict_review

logger = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.models = load_models()
    yield


app = FastAPI(
    title="Tourist Reviews ABSA API",
    description="Aspect-Based Sentiment Analysis of tourist reviews",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory="static"), name="static")


class ReviewRequest(BaseModel):
    text: str = Field(min_length=1)
    lang: str = Field(default="en")


class AspectResult(BaseModel):
    aspect_category: str
    sentiment: str
    category_score: float


class ReviewResponse(BaseModel):
    overall: str
    aspects: list[AspectResult]


@app.get("/")
def home():
    return FileResponse("index.html")


@app.post("/analyze", response_model=ReviewResponse)
def analyze_review(request: ReviewRequest):
    if request.lang not in ["ru", "en"]:
        raise HTTPException(
            status_code=400,
            detail="Language must be 'ru' or 'en'"
        )

    try:
        return predict_review(request.text, app.state.models)

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception:
        logger.exception("Model prediction failed")
        raise HTTPException(
            status_code=500,
            detail="Model prediction failed"
        )
    @app.get("/health")
    def health_check():
        models_loaded = hasattr(app.state, "models") and app.state.models is not None

    return {
    "status": "ok" if models_loaded else "error",
    "models_loaded": models_loaded
    }
        
