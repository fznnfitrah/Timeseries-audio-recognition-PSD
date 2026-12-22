# Audio Recognition (Single Label) — PSD

Klasifikasi audio single-label (Tugas Proyek Sains Data / Time Series).

## Isi
- `app.py` — aplikasi (Streamlit) untuk inferensi.
- `requirements.txt` — dependensi Python.
- `single_label/` — aset/data/eksperimen pendukung.

## Menjalankan
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux:   source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Catatan
Pastikan model/berkas pendukung yang dibutuhkan `app.py` tersedia di path yang sesuai.
