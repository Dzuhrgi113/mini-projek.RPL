# Audit Machine Learning dan Pengambilan Keputusan

> **Status verifikasi lanjutan — 6 Desember 2026:** Setelah perbaikan, 75 test otomatis lulus (`unittest discover`) dan smoke test Streamlit berhasil mengembalikan HTTP 200 pada `127.0.0.1:8502`. Artefak model telah dilatih ulang setelah normalisasi kategori kosong.

## Ringkasan Eksekutif

Audit dilakukan terhadap `scripts/train_model.py`, `scripts/preprocessing.py`, `app.py`, `src/rag_engine.py`, `src/ai_router.py`, `src/ai_safety.py`, artefak pada `models/`, dan dataset `data/heart_disease.csv`.

Kesimpulan utama:

1. **Skema 13 fitur antara training dan inferensi pada jalur utama sudah konsisten secara nama, urutan kanonik, tipe, encoding, dan scaling.** Model memakai pipeline tersimpan sehingga preprocessing inferensi tidak dihitung ulang secara terpisah.
2. **Artefak produksi bukan XGBoost.** `models/metrics.json` menyatakan model terbaik dan model tersimpan adalah `random_forest`; XGBoost hanya salah satu kandidat pembanding.
3. **Threshold produksi 0,4138 dipilih untuk memprioritaskan recall**, dan pada hold-out menghasilkan recall 0,9314, precision 0,7917, serta 7 false negative dan 25 false positive. Namun, threshold tersebut belum dikalibrasi sebagai probabilitas klinis.
4. **Risiko validitas eksternal dan out-of-distribution masih terbuka.** Dataset berasal dari empat sumber, tetapi evaluasi memakai random split; rentang input UI juga lebih luas daripada rentang yang terlihat pada data training.
5. **Konteks skor ML sudah diteruskan ke prompt RAG/Gemini.** Setelah perbaikan, seluruh jalur rekomendasi memakai final gate yang mewajibkan disclaimer edukasi dan istilah pendukung sudah diseragamkan.

Status keseluruhan: **layak sebagai prototipe skrining/edukasi dengan guardrail tambahan, belum cukup untuk dianggap sebagai probabilitas risiko klinis atau sistem keputusan medis tervalidasi.**

---

## 1. Kecocokan Training, Dataset, dan Inferensi

### 1.1 Skema fitur

Skema kanonik pada `scripts/preprocessing.py:25-27` adalah:

```text
age, trestbps, chol, fbs, thalach, exang, oldpeak, ca,
sex, cp, restecg, slope, thal
```

Ini berisi 13 parameter yang sama dengan parameter pada form dan prompt ekstraksi dokumen:

```text
age, sex, cp, trestbps, chol, fbs, restecg, thalach,
exang, oldpeak, slope, ca, thal
```

Urutan tampilan memang berbeda, tetapi hal tersebut aman karena `prepare_input()` mengembalikan kolom dalam urutan `ALL_FEATURES` pada `scripts/preprocessing.py:117-140`. Form manual di `app.py:4734-4744` dan prompt OCR di `app.py:3059-3073` memakai nama dan label kategori yang sama.

### 1.2 Tipe data, encoding, dan scaling

| Kelompok | Training | Inferensi | Penilaian |
|---|---|---|---|
| `age`, `trestbps`, `chol`, `thalach`, `oldpeak`, `ca` | numerik | number input/OCR dikonversi numerik | Konsisten |
| `fbs`, `exang` | boolean dikonversi 0/1 | toggle form atau OCR dikonversi `_coerce_binary()` | Konsisten |
| `sex`, `cp`, `restecg`, `slope`, `thal` | string kategorikal + one-hot | string kategori yang sama | Konsisten |
| numerik | median imputation + `StandardScaler` | transform melalui pipeline tersimpan | Konsisten |
| kategorikal | most-frequent imputation + `OneHotEncoder(handle_unknown="ignore")` | transform melalui pipeline tersimpan | Konsisten untuk kategori valid |

Pipeline dibuat pada `scripts/preprocessing.py:98-114` dan dipakai dalam training pada `scripts/train_model.py:223`. Saat inferensi, aplikasi memanggil pipeline tersimpan pada `app.py:3206-3222`; aplikasi tidak melakukan scaling atau encoding manual kedua kalinya.

Pemeriksaan sinkronisasi juga cukup baik: `app.py:3214-3221` membandingkan `feature_names_in_`, `training_metadata_`, dan `MODEL_VERSION` sebelum prediksi.

### 1.3 Temuan ketidaksesuaian preprocessing

#### Temuan M-01 — nilai kategorikal kosong pada dataset tidak dinormalisasi menjadi missing — **SUDAH DIPERBAIKI**

Dataset berisi nilai kosong pada beberapa fitur kategorikal:

- `slope`: 309 baris kosong;
- `thal`: 486 baris kosong;
- `restecg`: 2 baris kosong.

Pada `build_training_frame()` (`scripts/preprocessing.py:88-93`), nilai kosong kategorikal tidak diubah menjadi `NaN`. Akibatnya, `OneHotEncoder` dapat mempelajari string kosong sebagai kategori tersendiri, bukan menjalankan imputasi `most_frequent` seperti yang dijelaskan pada komentar modul.

Jalur UI saat ini mewajibkan semua enum terisi, sehingga masalah ini tidak selalu terlihat pada input manual. Namun artefak model menjadi berbeda dari kebijakan preprocessing yang didokumentasikan dan berpotensi bermasalah pada sumber inferensi baru.

Perbaikan yang diterapkan pada `scripts/preprocessing.py`:

```python
for col in CATEGORICAL_FEATURES:
    df[col] = df[col].replace(r"^\\s*$", np.nan, regex=True)
```

Aturan yang sama kini diterapkan pada `prepare_input()` dan model telah dilatih ulang. Test baru memastikan string kosong/berisi spasi menjadi `NaN` dan diproses oleh imputer.

#### Temuan M-02 — mapping kategori lama berpotensi membingungkan

`CP_MAP`, `RESTECG_MAP`, `SLOPE_MAP`, dan `THAL_MAP` pada `scripts/preprocessing.py:34-38` tidak digunakan oleh pipeline aktif. Komentar di sekitar `prepare_input()` sudah benar bahwa model menerima label string, tetapi keberadaan mapping numerik dapat menyebabkan implementasi berikutnya mengirim kode angka ke encoder kategorikal.

Perbaikan: hapus mapping yang tidak digunakan atau jadikan fungsi normalisasi tunggal yang secara eksplisit mengubah kode lama ke label kanonik sebelum `prepare_input()`.

### 1.4 Data leakage dan validitas pembagian data

Hal yang sudah benar:

- `id`, `dataset`, dan `num` dibuang sebelum training (`scripts/preprocessing.py:81`).
- Target dibentuk dari `num > 0` (`scripts/preprocessing.py:78`).
- Imputasi, scaling, dan one-hot berada di dalam `Pipeline`, sehingga statistik preprocessing dihitung di dalam fold training saat `GridSearchCV`.
- Threshold dipilih dari out-of-fold score pada bagian training, bukan dari hold-out test (`scripts/train_model.py:247-253`).
- Duplikasi klinis identik dibuang sebelum split (`scripts/train_model.py:194-200`).

Risiko yang masih ada:

#### Temuan M-03 — random split lintas sumber dapat membuat hasil terlalu optimistis

Data berjumlah 920 baris dari Cleveland, Hungary, Switzerland, dan VA Long Beach. Setelah dua duplikasi klinis identik dihapus, 918 baris digunakan. Pembagian saat ini adalah random stratified split (`scripts/train_model.py:205-209`), bukan split berbasis `dataset` atau validasi eksternal.

Konsekuensinya, distribusi dan pola spesifik rumah sakit yang sama muncul pada training dan test. Ini bukan leakage target langsung, tetapi dapat membuat metrik hold-out kurang merepresentasikan performa pada rumah sakit/populasi baru. Audit juga belum membuktikan tidak ada near-duplicate atau pasien yang sama karena kolom identitas pasien lintas sumber tidak tersedia.

Perbaikan:

- lakukan evaluasi `GroupKFold`/`StratifiedGroupKFold` dengan `dataset` sebagai group;
- sediakan leave-one-dataset-out validation;
- audit near-duplicate dengan jarak/kemiripan fitur;
- laporkan metrik per sumber, bukan hanya agregat.

### 1.5 Versi artefak

`models/metrics.json` mencatat artefak dilatih dengan Python 3.14.3, scikit-learn 1.9.1, pandas 3.1.0, numpy 2.5.4, dan joblib 1.6.0. Sementara `requirements.txt` memakai batas minimum, misalnya `scikit-learn>=1.3` dan `joblib>=1.3`, tanpa pin versi.

#### Temuan M-04 — risiko model tidak reproducible/kompatibel lintas environment

Memuat pickle/joblib dengan versi library yang berbeda dapat gagal atau mengubah perilaku. Perbaikan: pin versi yang menghasilkan artefak, simpan lockfile yang benar-benar dipakai deployment, dan lakukan pemeriksaan versi saat startup sebelum model digunakan.

---

## 2. Logika Keputusan dan Threshold

### 2.1 Pemilihan model

Training membandingkan Logistic Regression, Random Forest, dan XGBoost jika tersedia (`scripts/train_model.py:126-172`). Pemilihan memakai:

```text
0,6 × recall pada threshold 0,5 + 0,4 × ROC-AUC
```

Artefak aktual menunjukkan:

| Model | CV recall | CV ROC-AUC | Selection score |
|---|---:|---:|---:|
| Logistic Regression | 0,8128 | 0,8739 | 0,8373 |
| Random Forest | 0,8472 | 0,8781 | 0,8596 |
| XGBoost | 0,8374 | 0,8659 | 0,8488 |

Karena itu `best_model` adalah **Random Forest**, bukan XGBoost (`models/metrics.json:7`, `models/metrics.json:22-52`). Jika spesifikasi proyek memang mewajibkan XGBoost, artefak saat ini belum memenuhi spesifikasi tersebut. Jika pemilihan model otomatis memang disengaja, dokumentasi dan judul perlu diubah agar tidak menyebut sistem sebagai “XGBoost” secara spesifik.

### 2.2 Perhitungan skor

Pada inferensi (`app.py:3224-3227`):

```python
probability = MODEL.predict_proba(X)[0, 1]
label = probability >= PREDICTION_THRESHOLD
```

Dengan Random Forest, nilai tersebut adalah fraksi/estimasi voting pohon yang dipetakan ke kelas 1. Nilai ini **belum terbukti sebagai probabilitas klinis terkalibrasi**. UI sudah melakukan hal yang benar dengan menyebutnya “Skor Skrining Awal Model” dan menambahkan disclaimer bahwa skor bukan probabilitas klinis individual.

### 2.3 Threshold 0,4138

`_choose_threshold()` (`scripts/train_model.py:107-124`) mencari threshold dari precision-recall curve score OOF pada training dengan syarat recall minimal 0,90. Threshold yang terpilih adalah 0,4138 dan ditulis ke `models/metrics.json` serta metadata model.

Hasil hold-out yang tersedia:

| Threshold | Accuracy | Precision | Recall | F1 | Confusion matrix |
|---|---:|---:|---:|---:|---|
| 0,50 | 0,8207 | 0,8286 | 0,8529 | 0,8406 | TN 64, FP 18, FN 15, TP 87 |
| 0,4138 | 0,8261 | 0,7917 | 0,9314 | 0,8559 | TN 57, FP 25, FN 7, TP 95 |

Interpretasi: threshold 0,4138 sesuai tujuan skrining yang mengutamakan sensitivitas, tetapi konsekuensinya false positive meningkat. Hasil ini tidak boleh dibaca sebagai “risiko penyakit 41,38%”.

### 2.4 Temuan keputusan

#### Temuan D-01 — threshold klasifikasi tidak sama dengan kategori visual 40/70

Label model memakai threshold 0,4138 pada `app.py:3224-3227`. Namun kategori gauge memakai batas tetap:

- `risiko <= 40`: rendah;
- `40 < risiko <= 70`: sedang;
- `>70`: tinggi.

Logika ini berada pada `app.py:3555-3570`. Akibatnya, skor 0,405 dapat tampil sebagai “sedang” tetapi label klasifikasinya “Negatif”; skor 0,415 menjadi “sedang” dan “Positif”. Perbedaan ini tidak dijelaskan dengan cukup jelas kepada pengguna.

Perbaikan: pisahkan secara eksplisit dua konsep:

1. **label keputusan skrining** berdasarkan threshold validasi 0,4138; dan
2. **rentang presentasi skor**, jika tetap dipakai, dengan label “rentang tampilan” bukan status klinis.

Atau definisikan kategori berdasarkan threshold yang sama dan validasi klinis yang terdokumentasi.

#### Temuan D-02 — pemilihan model dan threshold tidak dioptimalkan pada kebijakan produksi yang sama

Model dipilih dengan skor recall+ROC-AUC pada threshold 0,5 (`scripts/train_model.py:218-228`), sedangkan produksi memakai threshold 0,4138. Sebaiknya model dipilih berdasarkan metrik pada threshold deployment, misalnya recall, precision, specificity, dan negative predictive value pada threshold yang sama.

#### Temuan D-03 — belum ada kalibrasi, confidence interval, atau analisis subgroup

Model Random Forest dapat menghasilkan skor yang diskriminatif tetapi tidak terkalibrasi. Belum terlihat:

- reliability diagram/Brier score;
- confidence interval bootstrap untuk metrik;
- metrik per jenis kelamin, kelompok usia, dan sumber dataset;
- analisis dampak threshold terhadap negative predictive value;
- validasi temporal atau eksternal.

Perbaikan: gunakan `CalibratedClassifierCV` hanya setelah desain validasi yang benar, laporkan calibration curve/Brier score, dan jangan menyebut output sebagai probabilitas sebelum kalibrasi diverifikasi.

#### Temuan D-04 — rentang input UI lebih luas daripada dukungan data training

Rentang yang terlihat pada data training adalah kira-kira:

```text
age      28–77
trestbps 0–200, dengan 0 diperlakukan missing
chol     0–603, dengan 0 diperlakukan missing
thalach  0–202, dengan 0 diperlakukan missing
oldpeak  -2,6–6,2
ca       0–3
```

Validator mengizinkan `age` 18–120, `trestbps` 70–250, `chol` 100–600, `thalach` 60–220, dan `oldpeak` -5–10 (`src/validators.py:13-19`). Random Forest tetap dapat memberi angka untuk area tersebut, tetapi angka itu merupakan extrapolation/out-of-distribution dan tidak memiliki bukti performa.

Perbaikan: tambahkan pemeriksaan dukungan training/rekayasa OOD, beri peringatan untuk nilai di luar kuantil/rentang referensi, dan validasi clinical range terpisah dari model range.

---

## 3. Verifikasi Prediksi, RAG, Gemini, dan Guardrails

### 3.1 Alur aktual

Alur utama yang berjalan adalah:

```text
Form manual/OCR
  -> validate_patient_data()
  -> prepare_input()
  -> pipeline Random Forest
  -> predict_proba()[kelas 1]
  -> skor x 100 dan label threshold 0,4138
  -> build_query() untuk retrieval ChromaDB
  -> top-3 dokumen RAG, bila tersedia
  -> prompt Gemini/9Router berisi data klinis + skor + label + RAG
  -> local safety check + review router jika router aktif
  -> narasi rekomendasi atau fallback statis
```

`render_output_page()` memanggil `prediksi_model()` pada `app.py:3555`. `gemini_rekomendasi()` kemudian mengambil konteks ChromaDB pada `app.py:3102-3121` dan menyisipkan:

- data klinis;
- skor dalam skala 0–100;
- label berdasarkan threshold;
- versi model;
- konteks RAG.

Prompt utama sudah memakai istilah “Skor skrining awal model (bukan probabilitas klinis)” pada `app.py:3043-3053`. Ini sesuai prinsip yang diminta.

### 3.2 Konsistensi RAG/ChromaDB

`src/rag_engine.py`:

- memakai embedding Gemini `gemini-embedding-001`;
- menyimpan metadata embedding model pada koleksi;
- menolak koleksi jika model embedding tidak sesuai;
- memilih koleksi aktif melalui manifest atomik;
- mengambil maksimal tiga dokumen relevan;
- fallback ke `knowledge_base.txt` bila RAG/API tidak tersedia.

`build_query()` pada `src/rag_engine.py:161-224` memasukkan sebagian sinyal klinis: tekanan darah, kolesterol, gula darah, usia/thalach, exang, cp, oldpeak, dan ca. Tidak semua 13 fitur digunakan untuk retrieval, tetapi seluruh data klinis tetap diteruskan ke prompt utama. Ini dapat diterima untuk retrieval berbasis indikator, asalkan dokumentasinya menjelaskan bahwa RAG hanya sumber edukasi, bukan mesin keputusan.

### 3.3 Temuan output dan guardrail

#### Temuan G-01 — jalur app tidak memakai pemeriksaan kelengkapan disclaimer — **SUDAH DIPERBAIKI**

`src/ai_router.py:269-297` menyediakan `_complete_lifestyle_text()` yang memastikan respons memuat penutup seperti “bukan diagnosis” dan dipakai oleh `generate_lifestyle_recommendation()`.

Namun `app.py:3177-3180` pada fallback Gemini hanya memeriksa:

```python
if ai_safety.is_safe_patient_text(text):
    return text
```

`is_safe_patient_text()` (`src/ai_safety.py:28-34`) memblokir nama obat dan beberapa kalimat diagnosis pasti, tetapi **tidak mewajibkan disclaimer**. Dengan demikian, respons yang lolos regex tetapi tidak menutup dengan “edukasi, bukan diagnosis” masih dapat ditampilkan.

Perbaikan diterapkan melalui `ai_router.patient_safe_lifestyle_text()`, yang menjadi final gate untuk jalur router dan fallback Gemini. Gate ini mewajibkan:

- istilah “Skor skrining awal model”;
- “bukan diagnosis”/“bukan pengganti dokter”;
- anjuran konsultasi tenaga kesehatan;
- instruksi darurat untuk gejala bahaya bila relevan.

#### Temuan G-02 — istilah “probabilitas risiko ML” masih muncul di prompt pendukung — **SUDAH DIPERBAIKI**

`src/ai_router.py:210-219` mengirim teks `PROBABILITAS RISIKO ML` ke model analis. Walaupun prompt utama memakai istilah yang benar, istilah ini tetap dapat memengaruhi narasi internal atau keluaran lanjutan.

Perbaikan diterapkan pada `src/ai_router.py`: istilah diubah menjadi `SKOR SKRINING AWAL MODEL` dan diberi penegasan bahwa skor bukan probabilitas klinis. Test baru memastikan istilah lama tidak muncul.

#### Temuan G-03 — AI hanya dijalankan untuk skor di atas 40, bukan threshold klasifikasi

`app.py:3774` memakai kondisi `risiko > 40.0` untuk memanggil AI. Threshold label sebenarnya 41,38/100. Ini menimbulkan area 40–41,38 ketika rekomendasi AI dibuat tetapi label model masih negatif.

Perbaikan: gunakan `label_positif` atau kebijakan yang terdokumentasi. Jika tujuan AI adalah memberi edukasi berdasarkan faktor klinis, AI boleh tetap berjalan untuk semua skor, tetapi alasan dan wording-nya harus konsisten dan tidak dikaitkan secara implisit dengan label positif.

#### Temuan G-04 — beberapa rekomendasi deterministik memakai heuristik sederhana

`saran_kartu()` pada `app.py:3230-3285` membuat saran berdasarkan ambang umum seperti kolesterol >200, tekanan darah >=140, dan thalach <90% dari `220-age`. Ini bukan keluaran model ML dan bukan hasil RAG. Saran tersebut perlu diberi label “edukasi umum/indikator” dan tidak boleh dianggap keputusan klinis personal.

#### Temuan G-05 — query RAG memakai istilah yang dapat terlalu menyimpulkan gejala

Pada `src/rag_engine.py:187-188`, `exang=True` diringkas sebagai “Nyeri dada saat beraktivitas fisik (angina)”. `exang` berarti exercise-induced angina dalam dataset, tetapi pada dokumen pengguna istilah tersebut sebaiknya tetap ditampilkan sebagai “nyeri dada saat aktivitas” dan diserahkan ke tenaga kesehatan untuk interpretasi. Ini mengurangi risiko model bahasa menganggapnya sebagai diagnosis.

### 3.4 Relevansi rekomendasi terhadap profil pasien

Secara teknis relevansi sudah diupayakan melalui tiga jalur:

1. data klinis penuh dimasukkan ke prompt;
2. `build_query()` membuat query RAG dari indikator pasien;
3. `saran_kartu()` membuat kartu berdasarkan kolesterol, tekanan darah, gula darah, usia, dan thalach.

Namun relevansi belum dapat disebut tervalidasi karena belum terlihat evaluasi manusia/klinis terhadap pasangan profil–rekomendasi, belum ada test suite untuk cakupan semua nilai klinis ekstrem, dan guardrail masih berbasis regex terbatas. Rekomendasi harus diposisikan sebagai edukasi gaya hidup, bukan tindakan medis.

---

## 4. Prioritas Perbaikan

### Prioritas P0 — sebelum dipakai lebih luas

1. Samakan istilah di seluruh prompt: “Skor skrining awal model”, bukan “probabilitas risiko ML”.
2. Terapkan satu final safety gate untuk semua respons Gemini/router, termasuk kewajiban disclaimer.
3. Jelaskan atau selaraskan threshold 0,4138 dengan kategori visual 40/70.
4. Tegaskan bahwa artefak saat ini Random Forest, bukan XGBoost.
5. Pin versi Python dan library yang digunakan untuk membuat `best_model.pkl`.

### Prioritas P1 — validitas model

1. Normalisasi string kosong kategorikal menjadi missing lalu retrain.
2. Tambahkan evaluasi per sumber dataset dan leave-one-dataset-out.
3. Tambahkan calibration curve, Brier score, confidence interval, dan subgroup analysis.
4. Tambahkan pemeriksaan OOD untuk input di luar dukungan training.
5. Pilih model dan threshold berdasarkan kebijakan deployment yang sama.

### Prioritas P2 — kualitas produk

1. Buat kontrak data tunggal untuk fitur, kategori, unit, dan rentang.
2. Tambahkan test integrasi OCR → review → preprocessing → model → RAG → guardrail.
3. Tambahkan audit isi rekomendasi berbasis skenario: skor rendah/tinggi, nilai ekstrem, gejala darurat, kategori kosong, dan data di luar rentang.
4. Pisahkan jelas skor ML, label skrining, rentang presentasi, dan rekomendasi edukasi pada UI.

---

## 5. Kesimpulan Akhir

Alur data utama sudah dirancang dengan fondasi yang baik: pipeline preprocessing dibagikan, feature schema diverifikasi saat startup, threshold disimpan sebagai metadata, data klinis diteruskan ke RAG/Gemini, dan terdapat fallback keselamatan.

Temuan paling material bukan ketidaksamaan urutan fitur, melainkan **risiko interpretasi dan validitas**: model aktual adalah Random Forest, skor belum terkalibrasi sebagai probabilitas klinis, threshold keputusan berbeda dari kategori visual, evaluasi belum cukup menguji perpindahan sumber, dan jalur rekomendasi `app.py` belum mewajibkan disclaimer dengan gate yang sama ketatnya dengan helper router.

Dengan perbaikan yang telah diterapkan, sistem lebih konsisten, dapat diaudit, dan lebih aman diposisikan sebagai alat skrining awal serta edukasi kesehatan. Validasi eksternal, kalibrasi probabilitas, dan analisis subgroup tetap merupakan pekerjaan lanjutan sebelum penggunaan klinis.

## 6. Validasi Setelah Perbaikan

Perintah yang berhasil dijalankan:

```text
python -m compileall -q app.py src scripts tests  -> PASS
unittest discover -s tests -p "test_*.py"          -> 75 tests, OK
Streamlit smoke test http://127.0.0.1:8502/       -> HTTP 200
```

Catatan non-blocking:

- Google Generative AI SDK menampilkan peringatan deprecation dan merekomendasikan migrasi ke `google.genai`; fungsi AI saat ini tetap lulus test dan fallback lokal.
- Beberapa test sengaja menghasilkan log error/ingestion warning untuk memverifikasi jalur kegagalan yang aman; status akhirnya tetap `OK`.

