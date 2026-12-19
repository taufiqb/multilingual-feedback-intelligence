import json
from pathlib import Path
import altair as alt
import pandas as pd
import requests
import streamlit as st


# ==================================================
# CONFIGURATION
# ==================================================

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR

API_URL = "http://127.0.0.1:8000"
PREDICT_ENDPOINT = f"{API_URL}/predict"
HEALTH_ENDPOINT = f"{API_URL}/health"

LANGS = {
    "ind": "Indonesian",
    "eng": "English",
    "jav": "Javanese",
}

TRACKS = {
    "A": "Track A — Combined TF-IDF + Logistic Regression",
    "B": "Track B — Fine-tuned XLM-RoBERTa",
}

LABELS = ["negative", "neutral", "positive"]


# ==================================================
# API COMMUNICATION
# ==================================================

def predict_one(text, language, track):
    """Send one prediction request to FastAPI."""
    response = requests.post(
        PREDICT_ENDPOINT,
        json={
            "text": text,
            "language": language,
            "track": track,
        },
        timeout=180,
    )

    if response.status_code != 200:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        raise RuntimeError(f"API error {response.status_code}: {detail}")

    return response.json()


def check_api():
    """Check FastAPI availability and model artifact presence."""
    try:
        response = requests.get(HEALTH_ENDPOINT, timeout=10)
        response.raise_for_status()
        return response.json()
    except requests.RequestException:
        return None


# ==================================================
# EVALUATION DATA
# ==================================================

def _normalise_metric_name(name):
    """Normalise metric names from the existing experiment CSV files."""
    value = str(name).strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "macro_f1_score": "macro_f1",
        "f1_macro": "macro_f1",
        "macro_precision_score": "macro_precision",
        "precision_macro": "macro_precision",
        "macro_recall_score": "macro_recall",
        "recall_macro": "macro_recall",
    }
    return aliases.get(value, value)


def load_track_a_metrics():
    """Read Track A test metrics for the selected Combined TF-IDF model."""
    path = ROOT / "results" / "baseline" / "baseline_results.csv"
    if not path.is_file():
        return None, f"Track A metrics file not found: {path}"

    data = pd.read_csv(path)
    required = {
        "language", "model", "split", "accuracy",
        "macro_precision", "macro_recall", "macro_f1",
    }
    if not required.issubset(data.columns):
        return None, (
            "Track A baseline_results.csv is missing columns: "
            + ", ".join(sorted(required - set(data.columns)))
        )

    selected = data[
        (data["model"].astype(str).str.lower() == "combined_tfidf")
        & (data["split"].astype(str).str.lower() == "test")
    ].copy()

    if selected.empty:
        return None, "No Track A combined_tfidf test records found."

    selected["language"] = selected["language"].astype(str).str.lower()
    selected["track"] = "A"
    return selected, None



def _read_track_b_language_metrics(language):
    """Read Track B MVP test metrics from the selected checkpoint metadata."""

    path = (
        ROOT
        / "models"
        / "track_b_mvp"
        / language.lower()
        / "metadata.json"
    )

    if not path.is_file():
        return None, f"Track B MVP metadata file not found: {path}"

    try:
        with path.open("r", encoding="utf-8") as file:
            metadata = json.load(file)
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"Could not read Track B MVP metadata: {exc}"

    if metadata.get("language") != language.lower():
        return None, (
            f"Track B MVP metadata language mismatch for: {language}"
        )

    if metadata.get("experiment_tag") != "track_b_multiseed_repro_20261217_01":
        return None, (
            f"Unexpected Track B MVP experiment for language: {language}"
        )

    metrics = metadata.get("test_metrics", {})
    required = {
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
    }

    if not required.issubset(metrics):
        missing = required - set(metrics)
        return None, (
            f"Track B MVP test_metrics missing fields: {sorted(missing)}"
        )

    result = {
        "language": language.lower(),
        "track": "B",
        "accuracy": float(metrics["accuracy"]),
        "macro_precision": float(metrics["macro_precision"]),
        "macro_recall": float(metrics["macro_recall"]),
        "macro_f1": float(metrics["macro_f1"]),
    }

    return result, None


def load_comparison_metrics():
    """Combine the existing Track A and Track B final test metrics."""
    track_a, error = load_track_a_metrics()
    if error:
        return None, error

    track_a = track_a[
        ["language", "accuracy", "macro_precision", "macro_recall", "macro_f1", "track"]
    ].copy()

    track_b_rows = []
    for language in LANGS:
        row, error = _read_track_b_language_metrics(language)
        if error:
            return None, error
        track_b_rows.append(row)

    track_b = pd.DataFrame(track_b_rows)
    combined = pd.concat([track_a, track_b], ignore_index=True)

    language_names = {
        "ind": "Indonesian",
        "eng": "English",
        "jav": "Javanese",
    }
    combined["language_name"] = combined["language"].map(language_names)
    combined["track_name"] = combined["track"].map({"A": "Track A", "B": "Track B"})

    return combined, None


# ==================================================
# STREAMLIT CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Multilingual Customer Feedback Intelligence",
    page_icon="💬",
    layout="wide",
)

st.title("💬 Multilingual Customer Feedback Intelligence")
st.caption(
    "FSB Advanced AI Engineering · Kelompok 1 · "
    "Indonesia, English, Javanese (NusaX)"
)

st.info(
    "Pilih experiment track dan bahasa secara manual. "
    "Aplikasi tidak melakukan language detection otomatis. "
    "Bahasa Jawa pada NusaX bukan benchmark khusus dialek Jawa Timuran."
)

selected_track = st.selectbox(
    "Experiment track / model",
    options=list(TRACKS),
    format_func=lambda key: TRACKS[key],
    key="selected_track",
)

# ==================================================
# BACKEND STATUS
# ==================================================

health = check_api()

if health and health.get("status") == "ok":
    artifacts = health.get("model_artifacts", {})
    st.success(
        f"Backend connected · Track {selected_track} selected · "
        "All six model artifacts available"
    )
elif health:
    st.warning(
        "Backend connected, tetapi ada model artifact yang belum tersedia. "
        "Periksa rincian di bawah."
    )
    st.json(health.get("model_artifacts", {}))
else:
    st.error(
        "FastAPI backend unavailable. "
        "Jalankan `uvicorn src.api:app --reload` di Terminal lain."
    )

# ==================================================
# APPLICATION TABS
# ==================================================

t1, t2, t3 = st.tabs([
    "Prediksi teks",
    "Analisis CSV",
    "Evaluasi model",
])


# ==================================================
# TAB 1: SINGLE TEXT PREDICTION
# ==================================================

with t1:
    lang = st.selectbox(
        "Bahasa komentar",
        list(LANGS),
        format_func=lambda x: LANGS[x],
        key="single_lang",
    )

    comment = st.text_area(
        "Komentar pelanggan",
        height=110,
        max_chars=5000,
        placeholder="Pelayanan sangat baik, terima kasih!",
    )

    if st.button("Analisis sentimen", type="primary", key="predict_single"):
        if not comment.strip():
            st.warning("Masukkan komentar terlebih dahulu.")
        elif health is None:
            st.error("Backend belum tersedia. Jalankan FastAPI terlebih dahulu.")
        else:
            try:
                with st.spinner(
                    f"Menganalisis menggunakan Track {selected_track} "
                    f"({LANGS[lang]})..."
                ):
                    result = predict_one(comment, lang, selected_track)

                sentiment = result["sentiment"].lower()
                if sentiment == "positive":
                    st.success(f"Sentimen: {sentiment.upper()}")
                elif sentiment == "negative":
                    st.error(f"Sentimen: {sentiment.upper()}")
                else:
                    st.info(f"Sentimen: {sentiment.upper()}")

                col1, col2 = st.columns(2)
                with col1:
                    st.metric(
                        "Skor keyakinan model",
                        f'{result["confidence"]:.1%}',
                    )
                with col2:
                    st.metric("Experiment track", result["track"])

                st.caption(
                    f"Model: {result.get('model_name', 'Not specified')} · "
                    f"Language: {result['language_name']}"
                )

                st.subheader("Probabilitas setiap kelas")
                probabilities = pd.Series(
                    result["probabilities"]
                ).reindex(LABELS)
                st.bar_chart(probabilities)

            except (requests.RequestException, RuntimeError, ValueError) as error:
                st.error(f"Gagal melakukan prediksi: {error}")


# ==================================================
# TAB 2: CSV ANALYSIS
# ==================================================

with t2:
    st.caption(
        f"Selected model: {TRACKS[selected_track]}. "
        "CSV wajib memiliki kolom text dan language (ind/eng/jav)."
    )

    uploaded = st.file_uploader(
        "Upload CSV: kolom text, language (ind/eng/jav)",
        type="csv",
        key="csv_upload",
    )

    st.caption(
        "Batas 1.000 baris per unggahan, panjang setiap teks "
        "maksimal 5.000 karakter. Hindari data pribadi pelanggan."
    )

    if uploaded is not None:
        try:
            data = pd.read_csv(uploaded)

            if not {"text", "language"}.issubset(data.columns):
                st.error("Kolom wajib: text dan language.")
            elif len(data) == 0:
                st.error("CSV tidak memiliki baris data.")
            elif len(data) > 1000:
                st.error("Maksimum 1.000 baris.")
            elif data[["text", "language"]].isna().any().any():
                st.error("Teks/bahasa tidak boleh kosong.")
            elif not data["language"].astype(str).str.lower().isin(LANGS).all():
                st.error("Kode bahasa tidak valid. Gunakan ind, eng, atau jav.")
            elif data["text"].astype(str).str.len().gt(5000).any():
                st.error("Ada teks yang melebihi 5.000 karakter.")
            else:
                data = data.copy()
                data["language"] = data["language"].astype(str).str.lower()

                st.write(f"Jumlah baris: **{len(data)}**")
                if st.button(
                    f"Analisis seluruh CSV — Track {selected_track}",
                    type="primary",
                    key="predict_csv",
                ):
                    if health is None:
                        st.error("Backend belum tersedia.")
                    else:
                        results = []
                        progress = st.progress(0)
                        status = st.empty()

                        try:
                            for index, row in enumerate(data.itertuples(index=False)):
                                status.text(
                                    f"Menganalisis baris {index + 1} "
                                    f"dari {len(data)}..."
                                )
                                result = predict_one(
                                    str(row.text),
                                    row.language,
                                    selected_track,
                                )
                                results.append(result)
                                progress.progress((index + 1) / len(data))

                            data["track"] = selected_track
                            data["sentiment"] = [r["sentiment"] for r in results]
                            data["confidence"] = [r["confidence"] for r in results]
                            data["model_name"] = [r["model_name"] for r in results]
                            for label in LABELS:
                                data[f"probability_{label}"] = [
                                    r["probabilities"].get(label, 0.0)
                                    for r in results
                                ]

                            status.empty()
                            st.success(
                                f"Berhasil menganalisis {len(data)} baris "
                                f"dengan Track {selected_track}."
                            )

                            st.subheader("Prediction Results")
                            st.dataframe(data, use_container_width=True)

                            st.subheader("Sentiment Distribution")
                            st.bar_chart(
                                data.groupby(
                                    ["language", "sentiment"]
                                ).size().unstack(fill_value=0)
                            )

                            st.download_button(
                                "Download hasil CSV",
                                data.to_csv(index=False).encode("utf-8-sig"),
                                file_name=f"prediksi_sentimen_track_{selected_track.lower()}.csv",
                                mime="text/csv",
                            )

                        except (
                            requests.RequestException,
                            RuntimeError,
                            ValueError,
                        ) as error:
                            status.empty()
                            st.error(f"Gagal memproses CSV: {error}")

        except Exception as error:
            st.error(f"Gagal membaca CSV: {error}")


# ==================================================
# TAB 3: MODEL EVALUATION
# ==================================================

with t3:
    st.subheader("Perbandingan performa Track A dan Track B")
    st.caption(
        "Menggunakan hasil evaluasi test set yang tersimpan dari eksperimen. "
        "Angka ini bukan hasil pengujian ulang saat aplikasi dijalankan."
    )

    comparison, comparison_error = load_comparison_metrics()

    if comparison_error:
        st.warning(
            "Data evaluasi belum dapat dimuat: " + comparison_error
        )
    else:
        metric_labels = {
            "accuracy": "Accuracy",
            "macro_precision": "Macro Precision",
            "macro_recall": "Macro Recall",
            "macro_f1": "Macro-F1",
        }

        selected_metric = st.selectbox(
            "Pilih metrik evaluasi",
            options=list(metric_labels),
            format_func=lambda key: metric_labels[key],
            key="evaluation_metric",
        )

        chart_data = comparison.pivot(
            index="language_name",
            columns="track_name",
            values=selected_metric,
        ).reindex(["Indonesian", "English", "Javanese"])

        ##st.bar_chart(chart_data, y_label=metric_labels[selected_metric])

        chart_long = comparison.copy()

        chart_long["language_name"] = pd.Categorical(
            chart_long["language_name"],
            categories=["Indonesian", "English", "Javanese"],
            ordered=True
        )

        chart = (
            alt.Chart(chart_long)
            .mark_bar()
            .encode(
                x=alt.X(
                    "language_name:N",
                    title="Language",
                    sort=["Indonesian", "English", "Javanese"]
                ),
                xOffset=alt.XOffset("track_name:N"),
                y=alt.Y(
                    f"{selected_metric}:Q",
                    title=metric_labels[selected_metric],
                    scale=alt.Scale(domain=[0, 1])
                ),
                color=alt.Color(
                    "track_name:N",
                    title="Experiment Track"
                ),
                tooltip=[
                    "language_name",
                    "track_name",
                    alt.Tooltip(
                        f"{selected_metric}:Q",
                        format=".4f"
                    )
                ]
            )
            .properties(height=400)
        )

        st.altair_chart(chart, use_container_width=True)




        display = comparison[
            [
                "language_name",
                "track_name",
                "accuracy",
                "macro_precision",
                "macro_recall",
                "macro_f1",
            ]
        ].rename(
            columns={
                "language_name": "Language",
                "track_name": "Track",
                "accuracy": "Accuracy",
                "macro_precision": "Macro Precision",
                "macro_recall": "Macro Recall",
                "macro_f1": "Macro-F1",
            }
        )

        st.subheader("Test-set metrics")
        st.dataframe(
            display.style.format({
                "Accuracy": "{:.4f}",
                "Macro Precision": "{:.4f}",
                "Macro Recall": "{:.4f}",
                "Macro-F1": "{:.4f}",
            }),
            use_container_width=True,
            hide_index=True,
        )

        summary = (
            comparison.groupby("track")[[
                "accuracy", "macro_precision", "macro_recall", "macro_f1"
            ]]
            .mean()
            .rename(index={"A": "Track A", "B": "Track B"})
        )

        st.subheader("Mean metrics across the three languages")
        st.dataframe(
            summary.style.format("{:.4f}"),
            use_container_width=True,
        )

        st.info(
            "Perbandingan ini bersifat deskriptif. Perbedaan skor belum "
            "menunjukkan signifikansi statistik."
        )


# ==================================================
# FOOTER
# ==================================================

st.caption(
    "Prediksi AI mengandung ketidakpastian; bukan pengukuran "
    "kepuasan pelanggan yang telah tervalidasi untuk semua domain."
)
