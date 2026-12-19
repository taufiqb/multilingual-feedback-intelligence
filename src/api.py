from functools import lru_cache

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.predictor import (
    SentimentPredictor,
    SUPPORTED_LANGUAGES,
    SUPPORTED_TRACKS,
)


app = FastAPI(
    title="FSB Multilingual Customer Feedback API",
    description="Multilingual sentiment analysis using Track A and Track B models.",
    version="2.0.0",
)


class PredictionRequest(BaseModel):
    text: str = Field(
        min_length=1,
        max_length=5000,
        description="Customer feedback text",
    )
    language: str = Field(
        description="Language code: ind, eng, or jav",
    )
    track: str = Field(
        default="A",
        description="Experiment track: A (TF-IDF) or B (fine-tuned XLM-R)",
    )


@lru_cache(maxsize=1)
def predictor_cached() -> SentimentPredictor:
    return SentimentPredictor()


@app.get("/")
def root():
    return {
        "message": "FSB Multilingual Customer Feedback API",
        "status": "running",
        "version": "2.0.0",
        "supported_tracks": SUPPORTED_TRACKS,
        "supported_languages": SUPPORTED_LANGUAGES,
    }


@app.get("/health")
def health():
    try:
        predictor = predictor_cached()
        artifacts = predictor.check_artifacts()

        # Health is based on artifact presence. Model weights are loaded
        # only when a prediction is requested.
        return {
            "status": "ok" if artifacts["all_available"] else "degraded",
            "model_artifacts": artifacts,
            "models_loaded_into_memory": {
                "track_a": sorted(predictor._track_a_models.keys()),
                "track_b": sorted(predictor._track_b_models.keys()),
            },
        }
    except Exception as error:
        raise HTTPException(
            status_code=503,
            detail=f"Health check failed: {error}",
        ) from error


@app.get("/languages")
def languages():
    return SUPPORTED_LANGUAGES


@app.get("/tracks")
def tracks():
    return SUPPORTED_TRACKS


@app.post("/predict")
def predict(payload: PredictionRequest):
    try:
        return predictor_cached().predict(
            text=payload.text,
            language=payload.language,
            track=payload.track,
        )

    except (ValueError, TypeError) as error:
        raise HTTPException(
            status_code=422,
            detail=str(error),
        ) from error

    except FileNotFoundError as error:
        raise HTTPException(
            status_code=503,
            detail=str(error),
        ) from error
