import joblib
import librosa
import tsfel
import pandas as pd
import numpy as np
import os
import sounddevice as sd
from scipy.io.wavfile import write
import warnings

# Mengabaikan peringatan yang tidak relevan
warnings.filterwarnings('ignore', category=UserWarning, module='librosa')
warnings.filterwarnings('ignore', category=FutureWarning)

## =================================================================== ##
## ==> PASTE KEMBALI DAFTAR FITUR ANDA DI SINI <== ##
# Ganti list di bawah ini dengan list fitur yang sudah Anda dapatkan
# dari skrip pelatihan Anda.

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

## =================================================================== ##

def predict_audio(audio_signal, sr, model, scaler, feature_names_from_training):
    """
    Fungsi ini mengambil sinyal audio mentah dan melakukan seluruh pipeline prediksi.
    """
    print("\n1. Mengekstrak fitur dari audio menggunakan TSFEL...")
    try:
        cfg = tsfel.get_features_by_domain()
        features = tsfel.time_series_features_extractor(cfg, audio_signal, fs=sr, verbose=0)
    except Exception as e:
        print(f"Error saat ekstraksi fitur: {e}")
        return None, None

    print("2. Membersihkan dan menyeleksi fitur...")
    features.replace([np.inf, -np.inf], np.nan, inplace=True)
    features.dropna(axis=1, inplace=True)
    
    for col in feature_names_from_training:
        if col not in features.columns:
            print(f"Peringatan: Fitur '{col}' tidak ditemukan, akan diisi dengan 0.")
            features[col] = 0

    selected_features = features[feature_names_from_training]
    
    expected_order = scaler.feature_names_in_
    final_features = selected_features[expected_order]

    print("3. Melakukan normalisasi (scaling)...")
    scaled_features = scaler.transform(final_features)

    print("4. Melakukan prediksi...")
    prediction = model.predict(scaled_features)
    prediction_proba = model.predict_proba(scaled_features)

    # Mengembalikan hasil (prediction[0] untuk mengambil string dari array ['buka'])
    return prediction[0], prediction_proba[0]


# --- Program Utama ---
if __name__ == "__main__":
    MODEL_PATH = 'saved_models/random_forest_model.joblib'
    SCALER_PATH = 'saved_models/scaler.joblib'

    if not os.path.exists(MODEL_PATH) or not os.path.exists(SCALER_PATH):
        print("Error: File model atau scaler tidak ditemukan!")
        exit()

    print("Memuat model Random Forest dan scaler...")
    loaded_model = joblib.load(MODEL_PATH)
    loaded_scaler = joblib.load(SCALER_PATH)
    print("Model dan scaler berhasil dimuat. ✅")
    
    while True:
        print("\n" + "="*40)
        print("      PROGRAM PREDIKSI SUARA BUKA/TUTUP")
        print("="*40)
        print("Pilih Opsi:")
        print("1. Rekam Suara Baru dari Mikrofon")
        print("2. Analisis dari File Audio (.wav, .mp3, .aac)")
        print("3. Keluar")
        choice = input("Masukkan pilihan Anda (1/2/3): ")

        audio_data = None
        sample_rate = None

        if choice == '1':
            duration = 3
            print(f"\nSiap-siap... Merekam selama {duration} detik.")
            audio_data = sd.rec(int(duration * 44100), samplerate=44100, channels=1, dtype='float32')
            sd.wait()
            audio_data = audio_data.flatten()
            sample_rate = 44100
            print("Rekaman selesai.")
        
        elif choice == '2':
            file_path = input("Masukkan path lengkap ke file audio Anda: ")
            try:
                audio_data, sample_rate = librosa.load(file_path, sr=None)
                print(f"File '{file_path}' berhasil dimuat.")
            except Exception as e:
                print(f"Error: Gagal memuat file audio. {e}")
                continue
        
        elif choice == '3':
            print("Terima kasih, program ditutup.")
            break
        
        else:
            print("Pilihan tidak valid, silakan coba lagi.")
            continue
        
        if audio_data is not None:
            # Lakukan prediksi
            prediction_label, prediction_proba = predict_audio(
                audio_data, 
                sample_rate, 
                loaded_model, 
                loaded_scaler, 
                FITUR_TERPILIH
            )
            
            if prediction_label is not None:
                # ==========================================================
                # PERBAIKAN FINAL ADA DI SINI
                # ==========================================================
                # Kita tidak perlu kamus lagi, karena model sudah memberi nama labelnya
                confidence = np.max(prediction_proba) * 100
                
                print("\n" + "#"*15 + " HASIL PREDIKSI " + "#"*15)
                print(f"       Hasil           : {prediction_label.upper()}")
                print(f"       Keyakinan (Confidence) : {confidence:.2f}%")
                print("#"*47)