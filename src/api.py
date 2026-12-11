
from functools import lru_cache

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.predictor import SentimentPredictor, SUPPORTED_LANGUAGES


app = FastAPI(
    title="FSB Multilingual Customer Feedback API",
    description="NusaX multilingual sentiment analysis API",
    version="1.0.0",
)


class PredictionRequest(BaseModel):
    text: str = Field(
        min_length=1,
        max_length=5000,
        description="Input text"
    )
    language: str = Field(
        description="Language code: ind, eng, or jav"
    )


@lru_cache(maxsize=1)
def predictor_cached():
    return SentimentPredictor()


@app.get("/")
def root():
    return {
        "message": "FSB Multilingual Customer Feedback API",
        "status": "running"
    }


@app.get("/health")
def health():
    try:
        predictor_cached().load_all()

        return {
            "status": "ok",
            "model_loaded": True
        }

    except FileNotFoundError as error:
        raise HTTPException(
            status_code=503,
            detail=str(error)
        ) from error


@app.get("/languages")
def languages():
    return SUPPORTED_LANGUAGES


@app.post("/predict")
def predict(payload: PredictionRequest):
    try:
        return predictor_cached().predict(
            text=payload.text,
            language=payload.language
        )

    except (ValueError, TypeError) as error:
        raise HTTPException(
            status_code=422,
            detail=str(error)
        ) from error

    except FileNotFoundError as error:
        raise HTTPException(
            status_code=503,
            detail=str(error)
        ) from error
