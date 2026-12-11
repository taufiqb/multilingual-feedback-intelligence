import json
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parent
API_URL = "http://127.0.0.1:8000"

LANGS = {
    "ind": "Indonesian",
    "eng": "English",
    "jav": "Javanese",
}

LABELS = ["negative", "neutral", "positive"]


def predict_one(text, language):
    response = requests.post(
        f"{API_URL}/predict",
        json={"text": text, "language": language},
        timeout=30,
    )
    response.raise_for_status()
    return response.json()


def check_api():
    try:
        response = requests.get(
            f"{API_URL}/health", timeout=5
        )
        response.raise_for_status()
        return response.json()
    except requests.RequestException:
        return None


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
    "Bahasa dipilih manual, tidak dideteksi otomatis. "
    "Bahasa Jawa dalam data NusaX bukan benchmark khusus dialek Jawa Timuran."
)

health = check_api()

if health and health.get("model_loaded"):
    st.success("Backend connected · All three models loaded")
else:
    st.error(
        "FastAPI tidak tersedia. Jalankan "
        "'uvicorn src.api:app --reload' di Terminal lain."
    )
    st.stop()


t1, t2, t3 = st.tabs([
    "Prediksi teks",
    "Analisis CSV",
    "Evaluasi model",
])


# TAB 1: SINGLE TEXT PREDICTION
with t1:
    lang = st.selectbox(
        "Bahasa komentar",
        list(LANGS),
        format_func=lambda x: LANGS[x],
    )

    comment = st.text_area(
        "Komentar pelanggan",
        height=110,
        max_chars=5000,
        placeholder="Pelayanan sangat baik, terima kasih!",
    )

    if st.button("Analisis sentimen", type="primary"):
        if not comment.strip():
            st.warning("Masukkan komentar terlebih dahulu.")
        else:
            try:
                with st.spinner("Menganalisis sentimen..."):
                    result = predict_one(comment, lang)

                sentiment = result["sentiment"].lower()

                if sentiment == "positive":
                    st.success(f"Sentimen: {sentiment.upper()}")
                elif sentiment == "negative":
                    st.error(f"Sentimen: {sentiment.upper()}")
                else:
                    st.info(f"Sentimen: {sentiment.upper()}")

                st.metric(
                    "Skor keyakinan model",
                    f'{result["confidence"]:.1%}',
                )

                probabilities = pd.Series(
                    result["probabilities"]
                ).reindex(LABELS)

                st.subheader("Probabilitas setiap kelas")
                st.bar_chart(probabilities)

            except requests.RequestException as e:
                st.error(f"Gagal menghubungi API: {e}")


# TAB 2: CSV ANALYSIS
with t2:
    uploaded = st.file_uploader(
        "Upload CSV: kolom text, language (ind/eng/jav)",
        type="csv",
    )

    st.caption(
        "Maksimum 1.000 baris; panjang teks maksimal "
        "5.000 karakter. Hindari data pribadi pelanggan."
    )

    if uploaded is not None:
        try:
            data = pd.read_csv(uploaded)

            if not {"text", "language"}.issubset(data.columns):
                st.error("Kolom wajib: text dan language")

            elif len(data) > 1000:
                st.error("Maksimum 1.000 baris.")

            elif data[["text", "language"]].isna().any().any():
                st.error("Teks atau bahasa tidak boleh kosong.")

            elif not data["language"].isin(LANGS).all():
                st.error("Kode bahasa harus ind, eng, atau jav.")

            elif data["text"].astype(str).str.len().gt(5000).any():
                st.error("Ada teks yang melebihi 5.000 karakter.")

            elif st.button("Analisis seluruh CSV", type="primary"):
                results = []
                progress = st.progress(0)
                status = st.empty()

                try:
                    for i, row in enumerate(data.itertuples()):
                        status.text(
                            f"Menganalisis baris {i + 1} "
                            f"dari {len(data)}..."
                        )

                        results.append(
                            predict_one(str(row.text), row.language)
                        )
                        progress.progress((i + 1) / len(data))

                    data["sentiment"] = [
                        r["sentiment"] for r in results
                    ]
                    data["confidence"] = [
                        r["confidence"] for r in results
                    ]

                    st.success(
                        f"Berhasil menganalisis {len(data)} baris."
                    )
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
                        file_name="prediksi_sentimen.csv",
                        mime="text/csv",
                    )

                except (requests.RequestException, ValueError) as e:
                    st.error(f"Gagal memproses CSV: {e}")

        except Exception as e:
            st.error(f"Gagal membaca CSV: {e}")


# TAB 3: MODEL EVALUATION
with t3:
    path = ROOT / "reports" / "metrics.json"

    if path.is_file():
        metrics = json.loads(
            path.read_text(encoding="utf-8")
        )

        st.metric(
            "Macro-F1 keseluruhan (test)",
            f'{metrics["overall"]["macro_f1"]:.3f}',
        )

        frame = pd.DataFrame([
            {
                "language": LANGS[k],
                **{
                    p: v for p, v in m.items()
                    if p != "confusion_matrix"
                },
            }
            for k, m in metrics["per_language"].items()
        ])

        st.dataframe(frame, use_container_width=True)

        st.bar_chart(
            frame.set_index("language")[["accuracy", "macro_f1"]]
        )

        language = st.selectbox(
            "Confusion matrix",
            list(LANGS),
            format_func=lambda x: LANGS[x],
        )

        matrix = pd.DataFrame(
            metrics["per_language"][language]["confusion_matrix"],
            index=LABELS,
            columns=LABELS,
        )

        st.caption(
            "Baris = label sebenarnya; kolom = prediksi. "
            "Urutan: negative, neutral, positive."
        )
        st.dataframe(matrix)

    else:
        st.warning("reports/metrics.json belum tersedia.")

st.caption(
    "Prediksi AI mengandung ketidakpastian; bukan pengukuran "
    "kepuasan pelanggan yang telah tervalidasi untuk semua domain."
)
