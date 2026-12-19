"""Unified multilingual sentiment predictor for Track A and Track B MVP.

Track A: results/baseline/model_{language}_combined_tfidf.joblib
Track B: models/track_b_mvp/{language}/best_model.pt + metadata.json
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib

SUPPORTED_LANGUAGES = {
    "ind": "Indonesian",
    "eng": "English",
    "jav": "Javanese",
}
SUPPORTED_TRACKS = {
    "A": "Combined TF-IDF + Logistic Regression",
    "B": "Fine-tuned XLM-RoBERTa (MVP)",
}
SENTIMENT_LABELS = ("negative", "neutral", "positive")
EXPECTED_LABEL2ID = {"negative": 0, "neutral": 1, "positive": 2}


class SentimentPredictor:
    """Load and run one of six language/track-specific sentiment models."""

    def __init__(
        self,
        project_root: str | Path | None = None,
        track_a_dir: str | Path | None = None,
        track_b_dir: str | Path | None = None,
    ) -> None:
        root = (
            Path(project_root).expanduser().resolve()
            if project_root is not None
            else Path(__file__).resolve().parents[1]
        )
        self.track_a_dir = (
            Path(track_a_dir).expanduser().resolve()
            if track_a_dir is not None
            else root / "results" / "baseline"
        )
        self.track_b_dir = (
            Path(track_b_dir).expanduser().resolve()
            if track_b_dir is not None
            else root / "models" / "track_b_mvp"
        )
        self._track_a_models: dict[str, Any] = {}
        # model, tokenizer, device, max_length
        self._track_b_models: dict[str, tuple[Any, Any, Any, int]] = {}
        self._torch_device: Any | None = None

    @staticmethod
    def _validate_text(text: str) -> str:
        if not isinstance(text, str):
            raise TypeError("text must be a string.")
        text = text.strip()
        if not text:
            raise ValueError("text must not be empty.")
        if len(text) > 5000:
            raise ValueError("text must not exceed 5000 characters.")
        return text

    @staticmethod
    def _validate_language(language: str) -> str:
        if not isinstance(language, str):
            raise TypeError("language must be a string: ind, eng, or jav.")
        language = language.strip().lower()
        if language not in SUPPORTED_LANGUAGES:
            raise ValueError(
                f"Unsupported language '{language}'. "
                f"Choose one of: {', '.join(SUPPORTED_LANGUAGES)}."
            )
        return language

    @staticmethod
    def _validate_track(track: str) -> str:
        if not isinstance(track, str):
            raise TypeError("track must be 'A' or 'B'.")
        track = track.strip().upper()
        if track not in SUPPORTED_TRACKS:
            raise ValueError("Unsupported track. Choose 'A' or 'B'.")
        return track

    def _track_a_path(self, language: str) -> Path:
        return self.track_a_dir / f"model_{language}_combined_tfidf.joblib"

    def _track_b_dir_for_language(self, language: str) -> Path:
        return self.track_b_dir / language

    def _track_b_checkpoint_path(self, language: str) -> Path:
        return self._track_b_dir_for_language(language) / "best_model.pt"

    def _track_b_metadata_path(self, language: str) -> Path:
        return self._track_b_dir_for_language(language) / "metadata.json"

    def check_artifacts(self) -> dict[str, Any]:
        """Check artifact presence without loading model weights."""
        track_a = {
            lang: self._track_a_path(lang).is_file()
            for lang in SUPPORTED_LANGUAGES
        }
        track_b = {
            lang: (
                self._track_b_checkpoint_path(lang).is_file()
                and self._track_b_metadata_path(lang).is_file()
            )
            for lang in SUPPORTED_LANGUAGES
        }
        return {
            "track_a": track_a,
            "track_b": track_b,
            "all_available": all(track_a.values()) and all(track_b.values()),
        }

    def load_all(self) -> None:
        """Backward-compatible artifact check; weights remain lazy-loaded."""
        status = self.check_artifacts()
        missing = []
        for lang, exists in status["track_a"].items():
            if not exists:
                missing.append(str(self._track_a_path(lang)))
        for lang, exists in status["track_b"].items():
            if not exists:
                missing.append(
                    f"{self._track_b_checkpoint_path(lang)} "
                    f"(and {self._track_b_metadata_path(lang)})"
                )
        if missing:
            raise FileNotFoundError("Missing model artifacts:\n" + "\n".join(missing))

    def _load_track_a(self, language: str) -> Any:
        if language not in self._track_a_models:
            path = self._track_a_path(language)
            if not path.is_file():
                raise FileNotFoundError(f"Track A model not found: {path}")
            self._track_a_models[language] = joblib.load(path)
        return self._track_a_models[language]

    def _get_torch_device(self, torch: Any) -> Any:
        if self._torch_device is None:
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                self._torch_device = torch.device("mps")
            elif torch.cuda.is_available():
                self._torch_device = torch.device("cuda")
            else:
                self._torch_device = torch.device("cpu")
        return self._torch_device

    def _read_track_b_metadata(self, language: str) -> dict[str, Any]:
        path = self._track_b_metadata_path(language)
        if not path.is_file():
            raise FileNotFoundError(f"Track B metadata not found: {path}")
        try:
            with path.open("r", encoding="utf-8") as file:
                metadata = json.load(file)
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"Unable to read Track B metadata: {error}") from error

        found_language = str(metadata.get("language", "")).strip().lower()
        if found_language != language:
            raise ValueError(
                f"Track B metadata language mismatch: expected '{language}', "
                f"found '{found_language or 'missing'}'."
            )
        model_name = metadata.get("model_name")
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError(f"Invalid model_name in metadata for '{language}'.")
        if metadata.get("label2id") != EXPECTED_LABEL2ID:
            raise ValueError(
                f"Unexpected label2id in metadata for '{language}': "
                f"{metadata.get('label2id')!r}."
            )
        max_length = metadata.get("max_length", 160)
        if not isinstance(max_length, int) or max_length <= 0:
            raise ValueError(f"Invalid max_length for '{language}': {max_length!r}.")
        metadata["max_length"] = max_length
        return metadata

    @staticmethod
    def _load_checkpoint(torch: Any, path: Path) -> dict[str, Any]:
        # Checkpoints are trusted local artifacts created by our training notebook.
        try:
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        except TypeError:  # compatibility with older PyTorch releases
            checkpoint = torch.load(path, map_location="cpu")
        if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
            raise ValueError(
                f"Invalid checkpoint: expected a dictionary containing "
                f"'model_state_dict' in {path}."
            )
        return checkpoint

    def _load_track_b(self, language: str) -> tuple[Any, Any, Any, int]:
        if language not in self._track_b_models:
            checkpoint_path = self._track_b_checkpoint_path(language)
            if not checkpoint_path.is_file():
                raise FileNotFoundError(f"Track B v2 checkpoint not found: {checkpoint_path}")

            metadata = self._read_track_b_metadata(language)
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            model_name = metadata["model_name"]
            label2id = metadata["label2id"]
            id2label = {index: label for label, index in label2id.items()}

            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModelForSequenceClassification.from_pretrained(
                model_name,
                num_labels=len(label2id),
                id2label=id2label,
                label2id=label2id,
            )

            checkpoint = self._load_checkpoint(torch, checkpoint_path)
            checkpoint_language = str(checkpoint.get("language", "")).strip().lower()
            if checkpoint_language != language:
                raise ValueError(
                    f"Checkpoint language mismatch: expected '{language}', "
                    f"found '{checkpoint_language or 'missing'}'."
                )
            if checkpoint.get("label2id") != EXPECTED_LABEL2ID:
                raise ValueError("Checkpoint label2id does not match the expected mapping.")
            if checkpoint.get("model_name") != model_name:
                raise ValueError(
                    "Model name mismatch between metadata and checkpoint: "
                    f"{model_name!r} != {checkpoint.get('model_name')!r}."
                )

            try:
                model.load_state_dict(checkpoint["model_state_dict"], strict=True)
            except RuntimeError as error:
                raise RuntimeError(
                    f"Track B v2 checkpoint is incompatible with {model_name} "
                    f"for '{language}': {error}"
                ) from error
            del checkpoint

            device = self._get_torch_device(torch)
            model.to(device)
            model.eval()
            self._track_b_models[language] = (
                model, tokenizer, device, metadata["max_length"]
            )
        return self._track_b_models[language]

    @staticmethod
    def _normalise_label(label: Any) -> str:
        value = str(label).strip().lower()
        if value not in SENTIMENT_LABELS:
            raise ValueError(
                f"Unexpected sentiment label {label!r}; "
                f"expected one of {SENTIMENT_LABELS}."
            )
        return value

    def _predict_track_a(self, text: str, language: str) -> dict[str, Any]:
        model = self._load_track_a(language)
        sentiment = self._normalise_label(model.predict([text])[0])
        if not hasattr(model, "predict_proba"):
            raise TypeError("Track A model must implement predict_proba().")
        raw_probs = model.predict_proba([text])[0]
        probs = {
            self._normalise_label(label): float(prob)
            for label, prob in zip(model.classes_, raw_probs)
        }
        return {
            "language": language,
            "language_name": SUPPORTED_LANGUAGES[language],
            "track": "A",
            "model_name": SUPPORTED_TRACKS["A"],
            "sentiment": sentiment,
            "confidence": probs[sentiment],
            "probabilities": {label: probs.get(label, 0.0) for label in SENTIMENT_LABELS},
        }

    def _predict_track_b(self, text: str, language: str) -> dict[str, Any]:
        import torch
        model, tokenizer, device, max_length = self._load_track_b(language)
        encoded = tokenizer(
            text, truncation=True, max_length=max_length, return_tensors="pt"
        )
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with torch.inference_mode():
            logits = model(**encoded).logits
            probs_tensor = torch.softmax(logits, dim=-1)[0].detach().cpu()
        if probs_tensor.numel() != len(SENTIMENT_LABELS):
            raise RuntimeError(
                f"Track B returned {probs_tensor.numel()} class scores; expected 3."
            )
        probs = {
            label: float(probs_tensor[index].item())
            for index, label in enumerate(SENTIMENT_LABELS)
        }
        sentiment = SENTIMENT_LABELS[int(torch.argmax(probs_tensor).item())]
        return {
            "language": language,
            "language_name": SUPPORTED_LANGUAGES[language],
            "track": "B",
            "model_name": SUPPORTED_TRACKS["B"],
            "sentiment": sentiment,
            "confidence": probs[sentiment],
            "probabilities": probs,
        }

    def predict(self, text: str, language: str, track: str = "A") -> dict[str, Any]:
        """Predict sentiment using the requested track and language."""
        text = self._validate_text(text)
        language = self._validate_language(language)
        track = self._validate_track(track)
        if track == "A":
            return self._predict_track_a(text, language)
        return self._predict_track_b(text, language)

    def predict_many(
        self, texts: list[str], language: str, track: str = "A"
    ) -> list[dict[str, Any]]:
        """Predict multiple texts using one language and one selected track."""
        language = self._validate_language(language)
        track = self._validate_track(track)
        return [self.predict(text, language, track) for text in texts]
