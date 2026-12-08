import math
from pathlib import Path

import streamlit as st
import joblib
import preprocessing
import kamus
from datetime import datetime
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

# Load Model
@st.cache_resource
def load_semua_komponen(model_dir: str = "./model_output"):
    model_dir = Path(model_dir)
    model_naive_bayes = joblib.load(model_dir / "model_naive_bayes.joblib")
    model_svm         = joblib.load(model_dir / "model_svm.joblib")
    vectorizer_loaded = joblib.load(model_dir / "tfidf_vectorizer.joblib")
    encoder_loaded    = joblib.load(model_dir / "label_encoder.joblib")

    stemmer_factory   = StemmerFactory()
    stemmer_loaded    = stemmer_factory.create_stemmer()

    sw_factory        = StopWordRemoverFactory()
    stop_words_loaded = set(sw_factory.get_stop_words()) | kamus.STOP_WORDS_JAWA

    return (
        model_naive_bayes,
        model_svm,
        vectorizer_loaded,
        encoder_loaded,
        stemmer_loaded,
        stop_words_loaded,
    )

# Predict
def probabilitas_penipuan(model, vektor, idx_penipuan: int) -> float:
    if hasattr(model, "predict_proba"):
        return float(model.predict_proba(vektor)[0][idx_penipuan])

    margin = max(-60.0, min(60.0, float(model.decision_function(vektor)[0])))
    if idx_penipuan != len(model.classes_) - 1:
        margin = -margin  # decision_function mengarah ke classes_[-1]
    return 1.0 / (1.0 + math.exp(-margin))

# Kata Kunci Pemicu
def kata_kunci_pemicu(model, vektor, vectorizer, idx_penipuan: int) -> list:
    try:
        idx_kata = vektor.nonzero()[1]
        if len(idx_kata) == 0:
            return []

        nama_fitur = vectorizer.get_feature_names_out()
        nilai      = vektor.toarray()[0]

        if hasattr(model, "feature_log_prob_"):          # Naive Bayes
            bobot = model.feature_log_prob_[idx_penipuan]
        else:                                            # LinearSVC / SVM terkalibrasi
            dasar = [
                getattr(m, "estimator", None) or getattr(m, "base_estimator", None)
                for m in getattr(model, "calibrated_classifiers_", [])
            ]
            dasar = [d for d in dasar if hasattr(d, "coef_")]
            if not dasar and hasattr(model, "coef_"):
                dasar = [model]
            if not dasar:
                return []

            if len(dasar) == 1:
                koef = dasar[0].coef_[0]
            else:  # rata-rata koefisien lintas fold kalibrasi
                koef = [
                    sum(d.coef_[0][i] for d in dasar) / len(dasar)
                    for i in range(len(dasar[0].coef_[0]))
                ]
            bobot = [koef[i] * nilai[i] for i in range(len(koef))]  # kontribusi ke margin
            if idx_penipuan != len(model.classes_) - 1:
                bobot = [-b for b in bobot]

        skor = sorted(
            ((nama_fitur[i], float(bobot[i])) for i in idx_kata),
            key=lambda x: x[1],
            reverse=True,
        )
        return [kata for kata, _ in skor[:3]]
    except Exception as e:
        print(f"Error mengekstrak kata kunci: {e}")
        return []

def status_prediksi(prediksi_lbl: str, prob_aman: float, prob_penipuan: float):
    if prediksi_lbl == 'penipuan':
        if prob_penipuan >= 0.80:
            return '🔴 RISIKO SANGAT TINGGI — Kemungkinan besar penipuan!', "error"
        if prob_penipuan >= 0.70:
            return '🟠 RISIKO TINGGI — Patut dicurigai sebagai penipuan.', "warning"
        return '🟡 RISIKO SEDANG — Perlu perhatian lebih.', "warning"

    if prob_aman >= 0.80:
        return '🟢 SANGAT AMAN — Pesan tampak tidak mencurigakan.', "success"
    return '🟡 KURANG AMAN — Tetap waspada.', "warning"

def prediksi_pesan(
    teks_input   : str,
    daftar_model : dict,
    vectorizer,
    encoder,
    stop_words   : set,
    stemmer,
    threshold    : float,
) -> dict:
    teks_bersih = preprocessing.preprocess_teks_lengkap(teks_input, stop_words, stemmer)

    if not teks_bersih.strip():
        return {"error": "Teks tidak mengandung konten yang bisa dianalisis."}

    vektor        = vectorizer.transform([teks_bersih])
    kode_penipuan = int(encoder.transform(["penipuan"])[0])

    per_model = {}
    model_nb = daftar_model.get("Naive Bayes")
    model_svm = daftar_model.get("SVM")

    # Cek kompatibilitas SVM
    if model_svm is not None and hasattr(model_svm, "calibrated_classifiers_"):
        try:
            est = model_svm.calibrated_classifiers_[0].estimator
            if est.coef_.shape[1] != vektor.shape[1]:
                del daftar_model["SVM"]
        except:
            pass

    for nama, model in daftar_model.items():
        idx_penipuan = list(model.classes_).index(kode_penipuan)
        prob_tipu    = probabilitas_penipuan(model, vektor, idx_penipuan)
        per_model[nama] = {
            "prediksi"  : "penipuan" if prob_tipu >= threshold else "aman",
            "prob_aman" : round(1.0 - prob_tipu, 4),
            "prob_tipu" : round(prob_tipu, 4),
            "kata_kunci": kata_kunci_pemicu(model, vektor, vectorizer, idx_penipuan),
        }

    if not per_model:
        return {"error": "Model tidak kompatibel atau tidak tersedia."}

    skor    = [h["prob_tipu"] for h in per_model.values()]
    sepakat = all(s >= threshold for s in skor) or all(s < threshold for s in skor)
    final   = sum(skor) / len(skor) if sepakat else max(skor)  # tidak sepakat -> bias aman

    if sepakat:
        prediksi_lbl  = "penipuan" if final >= threshold else "aman"
        status, warna = status_prediksi(prediksi_lbl, 1.0 - final, final)
    else:
        prediksi_lbl  = "penipuan"
        status, warna = '🟠 MODEL TIDAK SEPAKAT — Perlakukan sebagai mencurigakan.', "warning"

    kata_kunci = list(dict.fromkeys(
        kata for h in per_model.values() for kata in h["kata_kunci"]
    ))[:3]

    return {
        "teks_asli"    : teks_input,
        "teks_bersih"  : teks_bersih,
        "prediksi"     : prediksi_lbl,
        "prob_aman"    : round(1.0 - final, 4),
        "prob_penipuan": round(final, 4),
        "kepercayaan"  : round(max(final, 1.0 - final), 4),
        "status"       : status,
        "warna"        : warna,
        "kata_kunci"   : kata_kunci,
        "threshold"    : threshold,
        "waktu"        : datetime.now().strftime("%d-%m-%Y %H:%M"),
        "sepakat"      : sepakat,
        "per_model"    : per_model,
        "error"        : None,
    }
