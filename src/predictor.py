"""
Multilingual sentiment inference for the NusaX baseline MVP.

Expected model artifacts:
    results/baseline/model_ind_combined_tfidf.joblib
    results/baseline/model_eng_combined_tfidf.joblib
    results/baseline/model_jav_combined_tfidf.joblib

Place this file at:
    src/predictor.py

The saved artifacts are expected to be scikit-learn estimators/pipelines
that expose predict() and predict_proba().
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib


SUPPORTED_LANGUAGES = {
    "ind": "Indonesian",
    "eng": "English",
    "jav": "Javanese",
}

SENTIMENT_LABELS = {"positive", "negative", "neutral"}


class SentimentPredictor:
    """Load and run the selected NusaX model for each supported language."""

    def __init__(self, model_dir: str | Path | None = None) -> None:
        # This file is intended to live in <project_root>/src/predictor.py.
        project_root = Path(__file__).resolve().parents[1]
        self.model_dir = (
            Path(model_dir).expanduser().resolve()
            if model_dir is not None
            else project_root / "results" / "baseline"
        )
        self._models: dict[str, Any] = {}

    @staticmethod
    def _validate_language(language: str) -> str:
        if not isinstance(language, str):
            raise TypeError("language must be a string such as 'ind', 'eng', or 'jav'.")

        code = language.strip().lower()
        if code not in SUPPORTED_LANGUAGES:
            supported = ", ".join(SUPPORTED_LANGUAGES)
            raise ValueError(
                f"Unsupported language '{language}'. Supported codes: {supported}."
            )
        return code

    @staticmethod
    def _validate_text(text: str) -> str:
        if not isinstance(text, str):
            raise TypeError("text must be a string.")

        cleaned_text = text.strip()
        if not cleaned_text:
            raise ValueError("text must not be empty.")
        return cleaned_text

    def _model_path(self, language: str) -> Path:
        return self.model_dir / f"model_{language}_combined_tfidf.joblib"

    def _load_model(self, language: str) -> Any:
        """Load a model once and keep it in memory for subsequent predictions."""
        if language not in self._models:
            model_path = self._model_path(language)
            if not model_path.is_file():
                raise FileNotFoundError(
                    f"Model file not found: {model_path}\n"
                    "Check that the selected .joblib model exists in "
                    "results/baseline/."
                )

            self._models[language] = joblib.load(model_path)

        return self._models[language]

    @staticmethod
    def _normalise_label(label: Any) -> str:
        # NusaX labels are expected to be strings. Keep this conversion
        # defensive so NumPy string scalars are also handled.
        value = str(label).strip().lower()
        if value not in SENTIMENT_LABELS:
            raise ValueError(
                f"Unexpected model class {label!r}. Expected one of "
                f"{sorted(SENTIMENT_LABELS)}."
            )
        return value

    def predict(self, text: str, language: str) -> dict[str, Any]:
        """
        Predict sentiment for one text.

        Args:
            text: User-provided text.
            language: One of 'ind', 'eng', or 'jav'.

        Returns:
            A dictionary containing language, sentiment, confidence,
            and per-class probabilities.
        """
        language_code = self._validate_language(language)
        input_text = self._validate_text(text)
        model = self._load_model(language_code)

        prediction = model.predict([input_text])[0]
        sentiment = self._normalise_label(prediction)

        probabilities: dict[str, float] = {}
        confidence: float | None = None

        if hasattr(model, "predict_proba"):
            raw_probabilities = model.predict_proba([input_text])[0]
            model_classes = model.classes_

            probabilities = {
                self._normalise_label(class_label): float(probability)
                for class_label, probability in zip(
                    model_classes, raw_probabilities
                )
            }
            confidence = probabilities.get(sentiment)

        return {
            "language": language_code,
            "language_name": SUPPORTED_LANGUAGES[language_code],
            "sentiment": sentiment,
            "confidence": confidence,
            "probabilities": probabilities,
        }

    def predict_many(self, texts: list[str], language: str) -> list[dict[str, Any]]:
        """Predict a list of texts using one language-specific model."""
        language_code = self._validate_language(language)
        return [self.predict(text, language_code) for text in texts]

    def load_all(self) -> None:
        """Load all three models and fail early if any artifact is missing."""
        for language in SUPPORTED_LANGUAGES:
            self._load_model(language)


if __name__ == "__main__":
    # Quick local smoke test:
    # python -m src.predictor
    predictor = SentimentPredictor()
    example = predictor.predict(
        "Pelayanannya ramah dan makanannya enak.",
        language="ind",
    )
    print(example)
