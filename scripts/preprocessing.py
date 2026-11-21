# -*- coding: utf-8 -*-
"""
Modul preprocessing yang DIPAKAI BERSAMA oleh tahap training (notebook/skrip)
dan tahap inference (app.py Streamlit) agar tidak terjadi skew/drift antara
data latih dan data produksi.

Kebijakan preprocessing (hasil analisis Data Understanding):
1. Target biner: num > 0 -> 1 (ada penyakit jantung). Konvensi ini valid untuk
   seluruh sumber (Cleveland, Hungary, Switzerland, VA Long Beach).
2. Kolom `id` dan `dataset` dibuang (bukan fitur klinis).
3. Nilai 0 pada trestbps/chol/thalach dianggap sebagai missing data klinis
   (mustahil secara fisiologis) lalu diisi median per-kolom.
4. Kategorikal numerik (ca, thal, cp, restecg, slope) di-one-hot encode.
5. Bool (fbs, exang) -> 0/1. Missing pada kolom biner diisi modus.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Kolom yang menjadi fitur model (urutan kanonik)
NUMERIC_FEATURES = ["age", "trestbps", "chol", "fbs", "thalach", "exang", "oldpeak", "ca"]
CATEGORICAL_FEATURES = ["sex", "cp", "restecg", "slope", "thal"]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

TARGET = "target"

# Peta kategori -> kode angka (untuk input manual aplikasi & ekstraksi LLM)
CP_MAP = {
    "typical angina": 0, "atypical angina": 1, "non-anginal": 2, "asymptomatic": 3,
}
RESTECG_MAP = {"normal": 0, "st-t abnormality": 1, "lv hypertrophy": 2}
SLOPE_MAP = {"upsloping": 1, "flat": 2, "downsloping": 3}
THAL_MAP = {"normal": 1, "fixed defect": 3, "reversable defect": 7}


def load_raw(path: str = "data/heart_disease.csv") -> pd.DataFrame:
    """Muat dataset mentah UCI (gabungan beberapa rumah sakit).
    Normalisasi nama kolom: file ini memakai 'thalch', standar UCI 'thalach'."""
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = Path(__file__).resolve().parents[1] / candidate
    df = pd.read_csv(candidate)
    return df.rename(columns={"thalch": "thalach"})


def build_training_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Ubah data mentah -> frame bersih (fitur + target biner).

    Menghasilkan kolom dengan nama & semantik yang sama seperti yang
    dilihat model saat training, sehingga bisa dipakai lagi di inference.
    """
    df = df.copy()

    # --- 1. Target biner (num>0). Catatan Switzerland: 0 = sehat. ---
    df[TARGET] = (df["num"] > 0).astype(int)

    # --- 2. Buang kolom non-klinis ---
    df = df.drop(columns=[c for c in ["id", "dataset", "num"] if c in df.columns])

    # --- 3. Bool -> int ---
    for col in ["fbs", "exang"]:
        df[col] = df[col].map({True: 1, False: 0, "TRUE": 1, "FALSE": 0})

    # --- 4. Nol mustahil secara klinis -> NaN (hanya pada data mentah yang
    #        punya kolom 'dataset'; saat inference input manusia diasumsikan valid,
    #        namun aturan yang sama tetap aman diterapkan). ---
    for col in ["trestbps", "chol", "thalach"]:
        df[col] = df[col].replace({0: np.nan})
    # oldpeak boleh 0 (normal), tidak diubah. trestbps min riil >0.

    # --- 5. thal: '0' tidak ada di data ini; biarkan NaN ditangani pipeline ---
    return df[ALL_FEATURES + [TARGET]]


def make_preprocessor() -> ColumnTransformer:
    """ColumnTransformer kanonik: imputasi + one-hot + scaling."""
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", dtype=float)),
    ])
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, NUMERIC_FEATURES),
            ("cat", categorical_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def prepare_input(raw_values: dict) -> pd.DataFrame:
    """Konversi dict input mentah (dari form Streamlit atau ekstraksi Gemini)
    menjadi satu baris DataFrame siap model, dengan pembersihan yang sama
    seperti training (nol klinis-mustahil -> NaN, dll)."""
    row = dict(raw_values)
    # Keep categorical labels as strings: the fitted OneHotEncoder is trained
    # on the source labels, not on the legacy numeric category maps above.
    for col in ("fbs", "exang"):
        if col not in row:
            continue
        value = row[col]
        if isinstance(value, str):
            normalized = value.strip().lower()
            binary = {
                "true": 1, "1": 1, "yes": 1, "y": 1,
                "false": 0, "0": 0, "no": 0, "n": 0,
            }
            row[col] = binary.get(normalized, np.nan)
        elif isinstance(value, (bool, np.bool_)):
            row[col] = int(value)
        else:
            try:
                numeric = float(value)
            except (TypeError, ValueError):
                row[col] = np.nan
            else:
                row[col] = int(numeric) if numeric in (0, 1) else np.nan

    df = pd.DataFrame([row])
    # Kosongkan fitur yang tidak ikut diinput (mis. dokumen lab hanya punya sebagian)
    for col in ALL_FEATURES:
        if col not in df.columns:
            df[col] = np.nan
    for col in ["trestbps", "chol", "thalach"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").replace({0: np.nan})
    for col in ["age", "fbs", "exang", "oldpeak", "ca"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df[ALL_FEATURES]
