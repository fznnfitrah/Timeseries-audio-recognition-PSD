import streamlit as st
import joblib
import librosa
import tsfel
import pandas as pd
import numpy as np
import os
import io
import warnings
from st_audiorec import st_audiorec

# Mengabaikan peringatan yang tidak relevan
warnings.filterwarnings('ignore', category=UserWarning, module='librosa')
warnings.filterwarnings('ignore', category=FutureWarning)

# =================================================================== #
# ==> PASTE DAFTAR FITUR ANDA YANG BENAR DI SINI <== #
# Ganti list di bawah ini dengan list fitur yang sudah Anda dapatkan
# dari skrip pelatihan Anda. Ini WAJIB diisi dengan benar.

FITUR_TERPILIH = [
    '0_Wavelet energy_1837.5Hz', 
    '0_Power bandwidth', 
    '0_Wavelet energy_3675.0Hz', 
    '0_Wavelet variance_2756.25Hz', 
    '0_Wavelet variance_3675.0Hz', 
    '0_Median frequency', 
    '0_Wavelet standard deviation_3675.0Hz', 
    '0_Spectral entropy', 
    '0_Autocorrelation', 
    '0_Wavelet energy_2756.25Hz', 
    '0_Wavelet variance_1837.5Hz'
]
# =================================================================== #

# Konfigurasi halaman web
st.set_page_config(page_title="Prediksi Suara Buka-Tutup", page_icon="🔊", layout="centered")

@st.cache_resource
def load_assets():
    """
    Fungsi untuk memuat model dan scaler sekali saja agar aplikasi cepat.
    """
    model_path = 'saved_models/random_forest_model.joblib'
    scaler_path = 'saved_models/scaler.joblib'
    
    if not os.path.exists(model_path) or not os.path.exists(scaler_path):
        st.error("Error: File model atau scaler tidak ditemukan! Pastikan folder 'saved_models' ada di direktori yang sama dengan aplikasi ini.")
        return None, None
        
    try:
        model = joblib.load(model_path)
        scaler = joblib.load(scaler_path)
        return model, scaler
    except Exception as e:
        st.error(f"Gagal memuat aset model: {e}")
        return None, None

def predict_audio(audio_signal, sr, model, scaler, feature_names_from_training):
    """
    Fungsi pipeline lengkap untuk melakukan prediksi dari sinyal audio.
    """
    try:
        # 1. Ekstraksi Fitur
        cfg = tsfel.get_features_by_domain()
        features = tsfel.time_series_features_extractor(cfg, audio_signal, fs=sr, verbose=0)

        # 2. Pembersihan & Seleksi Fitur
        features.replace([np.inf, -np.inf], np.nan, inplace=True)
        features.dropna(axis=1, inplace=True)
        
        for col in feature_names_from_training:
            if col not in features.columns:
                features[col] = 0

        selected_features = features[feature_names_from_training]
        expected_order = scaler.feature_names_in_
        final_features = selected_features[expected_order]

        # 3. Normalisasi
        scaled_features = scaler.transform(final_features)

        # 4. Prediksi
        prediction = model.predict(scaled_features)
        prediction_proba = model.predict_proba(scaled_features)
        
        return prediction[0], prediction_proba[0]
    except Exception as e:
        st.error(f"Terjadi error saat analisis: {e}")
        return None, None

# --- UI (Tampilan Aplikasi) ---
st.title("🎤 Aplikasi Klasifikasi Suara")
st.write("Aplikasi ini dapat memprediksi apakah suara yang diberikan adalah perintah **'Buka'** atau **'Tutup'** menggunakan model Machine Learning.")

# Memuat model dan scaler
model, scaler = load_assets()

if model and scaler:
    # Membuat Tab untuk pilihan input
    tab1, tab2 = st.tabs(["📁 Unggah File Audio", "🎙️ Rekam Suara Langsung"])

    with tab1:
        st.header("Analisis dari File Audio")
        uploaded_file = st.file_uploader("Pilih file audio (.wav, .mp3, .aac)", type=['wav', 'mp3', 'aac'])

        if uploaded_file is not None:
            st.audio(uploaded_file, format='audio/wav')

            if st.button("Analisis File Audio", key="analisis_file"):
                with st.spinner('Menganalisis audio... Mohon tunggu...'):
                    try:
                        audio_data, sample_rate = librosa.load(uploaded_file, sr=None)
                        prediction_label, prediction_proba = predict_audio(audio_data, sample_rate, model, scaler, FITUR_TERPILIH)

                        if prediction_label:
                            confidence = np.max(prediction_proba) * 100
                            st.success(f"Prediksi Berhasil!")
                            col1, col2 = st.columns(2)
                            col1.metric("Hasil Prediksi", prediction_label.upper())
                            col2.metric("Tingkat Keyakinan", f"{confidence:.2f}%")
                    except Exception as e:
                        st.error(f"Gagal memuat file audio: {e}")

    with tab2:
        st.header("Analisis dari Rekaman Suara")
        st.info("Klik tombol rekam, ucapkan 'Buka' atau 'Tutup', lalu klik tombol stop.")
        
        # Komponen untuk merekam audio
        wav_audio_data = st_audiorec()

        if wav_audio_data is not None:
            st.audio(wav_audio_data, format='audio/wav')
            
            if st.button("Analisis Rekaman", key="analisis_rekaman"):
                with st.spinner('Menganalisis audio... Mohon tunggu...'):
                    try:
                        # librosa perlu objek 'file-like', jadi kita gunakan io.BytesIO
                        audio_data, sample_rate = librosa.load(io.BytesIO(wav_audio_data), sr=None)
                        prediction_label, prediction_proba = predict_audio(audio_data, sample_rate, model, scaler, FITUR_TERPILIH)

                        if prediction_label:
                            confidence = np.max(prediction_proba) * 100
                            st.success(f"Prediksi Berhasil!")
                            col1, col2 = st.columns(2)
                            col1.metric("Hasil Prediksi", prediction_label.upper())
                            col2.metric("Tingkat Keyakinan", f"{confidence:.2f}%")
                    except Exception as e:
                        st.error(f"Gagal memproses rekaman: {e}")
else:
    st.warning("Aplikasi tidak dapat berjalan karena model gagal dimuat.")

st.markdown("---")
st.write("Dibuat untuk Proyek Sains Data.")