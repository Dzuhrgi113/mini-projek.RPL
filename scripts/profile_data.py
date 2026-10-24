# -*- coding: utf-8 -*-
"""Profiling dataset heart_disease_uci.csv (Tahap Data Understanding CRISP-DM)."""
import pandas as pd

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 50)

df = pd.read_csv("data/heart_disease.csv")

print("SHAPE:", df.shape)
print("\nDTYPES:\n", df.dtypes)
print("\nMISSING VALUES:\n", df.isna().sum())
print("\nDUPLIKAT ROWS:", df.duplicated().sum())

print("\n--- Uniknya kolom kategorikal ---")
for col in ["sex", "dataset", "cp", "fbs", "restecg", "exang", "slope", "thal"]:
    print(f"\n{col}: {df[col].unique().tolist()}")

print("\n--- Distribusi num per dataset sumber (penting: tiap sumber punya konvensi beda!) ---")
print(df.groupby(["dataset", "num"]).size().unstack(fill_value=0))

print("\n--- Statistik numerik ---")
print(df[["age", "trestbps", "chol", "thalch", "oldpeak", "ca"]].describe())

print("\n--- Missing per kolom (hanya >0) ---")
miss = df.isna().sum()
print(miss[miss > 0])
