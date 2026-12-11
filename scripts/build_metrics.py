import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASELINE_DIR = ROOT / "results" / "baseline"
REPORT_DIR = ROOT / "reports"

LANGUAGES = ["ind", "eng", "jav"]
MODEL = "combined_tfidf"
SPLIT = "test"

metrics = {
    "overall": {},
    "per_language": {},
}

accuracies = []
macro_f1_scores = []

for lang in LANGUAGES:
    report_path = (
        BASELINE_DIR /
        f"report_{lang}_{MODEL}_{SPLIT}.json"
    )

    confusion_path = (
        BASELINE_DIR /
        f"confusion_{lang}_{MODEL}_{SPLIT}.csv"
    )

    if not report_path.exists():
        raise FileNotFoundError(report_path)

    if not confusion_path.exists():
        raise FileNotFoundError(confusion_path)

    with open(report_path, encoding="utf-8") as f:
        report = json.load(f)

    confusion = pd.read_csv(
        confusion_path,
        index_col=0
    )

    labels = ["negative", "neutral", "positive"]

    # Ensure the matrix uses the expected class order.
    confusion = confusion.reindex(
        index=labels,
        columns=labels
    )

    if confusion.isna().any().any():
        raise ValueError(
            f"Invalid confusion matrix for {lang}"
        )

    accuracy = float(report["accuracy"])
    macro = report["macro avg"]

    language_metrics = {
        "accuracy": accuracy,
        "macro_precision": float(macro["precision"]),
        "macro_recall": float(macro["recall"]),
        "macro_f1": float(macro["f1-score"]),
        "support": int(macro["support"]),
        "confusion_matrix": confusion.astype(int).values.tolist(),
    }

    metrics["per_language"][lang] = language_metrics

    accuracies.append(accuracy)
    macro_f1_scores.append(language_metrics["macro_f1"])

    print(
        f"{lang.upper()}: "
        f"Accuracy={accuracy:.4f}, "
        f"Macro-F1={language_metrics['macro_f1']:.4f}"
    )

metrics["overall"] = {
    "accuracy": sum(accuracies) / len(accuracies),
    "macro_f1": sum(macro_f1_scores) / len(macro_f1_scores),
    "model": MODEL,
    "split": SPLIT,
    "languages": LANGUAGES,
}

REPORT_DIR.mkdir(parents=True, exist_ok=True)

output_path = REPORT_DIR / "metrics.json"

with open(output_path, "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=4, ensure_ascii=False)

print("\nOverall metrics:")
print(f"Accuracy : {metrics['overall']['accuracy']:.4f}")
print(f"Macro-F1 : {metrics['overall']['macro_f1']:.4f}")

print(f"\nSaved successfully: {output_path}")
