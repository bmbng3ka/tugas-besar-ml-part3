# Aplikasi Prediksi Potensi Pembatalan Pesanan (Part 3)

Aplikasi web berbasis **PyTorch (`.pth`)**, **FastAPI**, dan **Vue.js 3** untuk memprediksi potensi pembatalan pesanan pada layanan pesan-antar makanan.

## Cara Menjalankan Aplikasi

1. Install dependensi:
   ```bash
   pip install -r requirements.txt
   ```
2. Jalankan server:
   ```bash
   uvicorn app:app --reload --port 8000
   ```
3. Buka browser dan akses:
   - `http://127.0.0.1:8000/`
