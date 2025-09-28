# Proyek Prediksi Waktu Pengiriman Makanan (ETA)

Proyek ini bertujuan untuk membangun model regresi Machine Learning yang andal untuk memprediksi waktu pengiriman makanan (`delivery_time_min`), mengidentifikasi faktor-faktor utama yang memengaruhinya, dan mendeploy model tersebut ke dalam sebuah aplikasi web interaktif menggunakan Streamlit.

## Aplikasi Web Streamlit

Aplikasi prediksi yang berfungsi penuh telah di-deploy menggunakan Streamlit dan dapat diakses melalui link berikut:

**[https://etafoodprediction.streamlit.app/](https://etafoodprediction.streamlit.app/)**


---
## Latar Belakang

Waktu pengiriman yang tidak akurat menjadi masalah utama dalam industri pengiriman makanan, yang berdampak negatif pada kepuasan pelanggan dan efisiensi operasional. Bagi pelanggan, estimasi waktu kedatangan (ETA) yang andal sangat krusial, dan kesalahan estimasi dapat menurunkan kepercayaan hingga menyebabkan pelanggan beralih ke kompetitor. Dari sisi operasional, kemampuan memprediksi waktu pengiriman secara tepat memungkinkan perusahaan untuk mengoptimalkan penugasan kurir dan meningkatkan efisiensi logistik secara keseluruhan.

---
## Gambaran Dataset

Dataset yang digunakan berisi informasi historis pengiriman yang mencakup berbagai faktor.

| Fitur | Definisi |
|---|---|
| `order_id` | Pengidentifikasi unik untuk setiap pesanan. |
| `distance_km` | Jarak pengiriman dalam satuan kilometer. |
| `weather` | Kondisi cuaca saat pengiriman (Clear, Rainy, Snowy, Foggy, Windy). |
| `traffic_level` | Kondisi lalu lintas yang dikategorikan sebagai Low, Medium, atau High. |
| `time_of_day` | Waktu saat pengiriman berlangsung (Morning, Afternoon, Evening, Night). |
| `vehicle_type` | Jenis kendaraan yang digunakan untuk pengiriman (Bike, Scooter, Car). |
| `preparation_time_min` | Waktu yang dibutuhkan untuk menyiapkan pesanan dalam satuan menit. |
| `courier_experience_yrs` | Pengalaman kurir dalam satuan tahun. |
| `delivery_time_min` | Total waktu pengiriman dalam menit **(variabel target)**. |

---
## Alur Kerja Proyek (Workflow)

Proyek ini dilaksanakan melalui beberapa tahapan utama:
1.  **Data Cleaning & Preprocessing**: Menangani nilai yang hilang (*missing values*) dan memastikan tipe data sudah benar.
2.  **Exploratory Data Analysis (EDA)**: Menganalisis data secara visual dan statistik untuk menemukan pola dan *insight*.
3.  **Feature Engineering**: Melakukan *encoding* pada fitur kategorikal (Ordinal & One-Hot Encoding) dan *scaling* pada fitur numerik.
4.  **Pemodelan & Evaluasi**: Membandingkan 12 model regresi menggunakan *cross-validation* untuk menemukan model dengan performa terbaik.
5.  **Deployment**: Membangun aplikasi web interaktif menggunakan Streamlit untuk menggunakan model yang telah dilatih.

---
## Hasil Pemodelan & Interpretasi

Metrik utama yang dipilih untuk evaluasi model adalah **RMSE** (*Root Mean Squared Error*) karena kemampuannya mengukur rata-rata kesalahan dalam satuan menit sambil memberi bobot hukuman lebih besar pada kesalahan prediksi yang sangat fatal.

### Hasil Cross Validation (Data `_v1` Unscaled)
Dari 12 model yang diuji, model-model linear menempati peringkat teratas dengan performa yang hampir identik.

| Model | R2 | MAE | MSE | RMSE |
| :--- | :--- | :--- | :--- | :--- |
| **ridge** | **0.748774** | **6.786039** | **123.53589** | **11.016653** |
| **lr** | **0.748692** | **6.787835** | **123.571269**| **11.018354** |
| **lasso** | **0.73535** | **7.262702** | **130.475455**| **11.309696** |
| **gbr** | **0.709844** | **7.575885** | **143.099298**| **11.836323** |

### Hasil Evaluasi Final (Data Test)
Model-model teratas kemudian dievaluasi pada data test. **Linear Regression (LR)** standar terpilih sebagai model final karena memberikan keseimbangan terbaik antara performa (RMSE terendah) dan kemudahan interpretasi.

| Model | R2 | MAE | MSE | RMSE |
| :--- | :--- | :--- | :--- | :--- |
| **lr** | **0.820719** | **6.065027** | **80.358628** | **8.964297** |
| **ridge** | **0.820667** | **6.066091**| **80.381711** | **8.965585** |
| **gbr** | **0.808228** | **6.488990** | **85.957375** | **9.271320** |
| **lasso** | **0.787045** | **6.809457** | **95.452231** | **9.769966** |

**Kesimpulan**: Hubungan antara fitur-fitur (jarak, cuaca, traffic) dan target (`delivery_time_min`) pada dataset ini bersifat sangat linear. Hal ini menegaskan bahwa model yang lebih sederhana, cepat, dan mudah diinterpretasikan ternyata adalah yang terbaik.

### Interpretasi Koefisien Model
Berikut adalah fitur-fitur dengan pengaruh terbesar berdasarkan koefisien dari model Linear Regression terpilih:

| Feature | Coefficient |
| :--- | :--- |
| **traffic_level** | **+5.306** |
| **weather_Snowy** | **+5.055** |
| weather_Clear | -4.258 |
| distance_km | +3.005 |
| weather_Windy | -2.662 |

* **`traffic_level` (+5.306)**: Kenaikan satu tingkat kemacetan (misal dari 'Low' ke 'Medium') akan menambah waktu pengiriman rata-rata sebesar **5.31 menit**.
* **`weather_Snowy` (+5.055)**: Jika cuaca bersalju, waktu pengiriman rata-rata akan bertambah sekitar **5.05 menit** dibandingkan kondisi cuaca baseline (cuaca referensi).

---
