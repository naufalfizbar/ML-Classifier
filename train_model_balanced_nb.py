import json
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

# ================== KONFIG DATASET ==================
# Ganti ke file dataset yang ingin dipakai:
# - DatasetML_v4_700_role_scaled.csv  (baru, Role=1..5, ada Nama_Hero)
# - DatasetML_v3_700.csv              (lama, tanpa Role)
DATASET_PATH = "DatasetML_v4_700_role_scaled.csv"

# ================== LOAD & CLEAN ==================
df = pd.read_csv(DATASET_PATH)

# Buang kolom teks yang tidak dipakai (kalau ada)
for col in ["Nama_Hero", "Nama Hero", "Hero", "Nama"]:
    if col in df.columns:
        df = df.drop(columns=[col])

# Normalisasi numerik aman
df["Avg_KDA"] = df["Avg_KDA"].astype(str).str.replace(",", ".", regex=False)
df["Avg_KDA"] = pd.to_numeric(df["Avg_KDA"], errors="coerce").fillna(0.0).clip(lower=0)

df["WinRate_Tim"] = pd.to_numeric(df["WinRate_Tim"], errors="coerce").fillna(0.0).clip(0, 100)

# Tier bisa angka 1..3 atau string Epic/Legend/Mythic
tier_map = {"Epic": 1, "Legend": 2, "Mythic": 3}
if df["Tier"].dtype == object:
    df["Tier"] = df["Tier"].map(tier_map).fillna(df["Tier"])
df["Tier"] = pd.to_numeric(df["Tier"], errors="coerce").fillna(1).clip(1, 3).round().astype(int)

# Pastikan kolom biner int
for bcol in ["Role_Value", "Hero_Combo"]:
    if bcol in df.columns:
        df[bcol] = pd.to_numeric(df[bcol], errors="coerce").fillna(0).round().astype(int).clip(0, 1)

# Role numerik 1..5 bila ada
if "Role" in df.columns:
    df["Role"] = pd.to_numeric(df["Role"], errors="coerce").fillna(3).round().astype(int).clip(1, 5)

df["Hasil"] = df["Hasil"].astype(str).str.strip()

# ================== PILIH FITUR ==================
candidate_features = ["Role", "Role_Value", "WinRate_Tim", "Avg_KDA", "Tier", "Hero_Combo"]
features = [c for c in candidate_features if c in df.columns and c != "Role_Value"]

# Jika tidak ada Role 1..5, pakai Role_Value
if "Role" not in features and "Role_Value" in df.columns:
    features = ["Role_Value", "WinRate_Tim", "Avg_KDA", "Tier", "Hero_Combo"]

# Safety: pastikan minimal 4 fitur
if len(features) < 4:
    raise ValueError(f"Fitur terlalu sedikit. Ditemukan: {features}. Cek kolom dataset.")

X = df[features].astype(float)
y = df["Hasil"]
LABELS = ["Kalah", "Menang"]

print(f"[INFO] Dataset: {DATASET_PATH}")
print(f"[INFO] Fitur dipakai: {features}")
print(f"[INFO] Kelas: {y.value_counts().to_dict()}")

# ================== SPLIT ==================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Split validasi untuk threshold tuning
X_tr, X_val, y_tr, y_val = train_test_split(
    X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
)

# ================== TRAIN (sementara) & TUNING THRESHOLD ==================
tmp = GaussianNB()
tmp.fit(X_tr, y_tr)
idx_pos_tmp = list(tmp.classes_).index("Menang")
proba_val = tmp.predict_proba(X_val)[:, idx_pos_tmp]

candidates = []
for t in np.linspace(0.40, 0.85, 46):  # 0.40..0.85 step 0.01
    yhat = np.where(proba_val >= t, "Menang", "Kalah")
    prec = precision_score(y_val, yhat, pos_label="Menang", zero_division=0)
    rec  = recall_score(y_val, yhat, pos_label="Menang", zero_division=0)
    f1   = f1_score(y_val, yhat, pos_label="Menang", zero_division=0)
    diff = abs(prec - rec)
    candidates.append((t, prec, rec, f1, diff))

balanced = [c for c in candidates if c[4] <= 0.20]
if balanced:
    best_t, best_prec, best_rec, best_f1, best_diff = max(balanced, key=lambda x: x[3])
    note = "F1 tertinggi dengan |P-R| ≤ 0.20"
else:
    best_t, best_prec, best_rec, best_f1, best_diff = max(candidates, key=lambda x: x[3])
    note = "F1 tertinggi (tanpa batas |P-R|)"

print(f"[VALID][GNB] best_t={best_t:.2f} "
      f"(Prec={best_prec:.2f}, Rec={best_rec:.2f}, F1={best_f1:.3f}, |P-R|={best_diff:.2f}) — {note}")

# ================== TRAIN FINAL ==================
model = GaussianNB()
model.fit(X_train, y_train)

cv_acc = cross_val_score(model, X_train, y_train, cv=5, scoring="accuracy").mean()

# ================== EVALUASI TEST (pakai best_t) ==================
# Perhatikan: pakai index kelas dari model final (bisa beda urutan dari tmp)
idx_pos = list(model.classes_).index("Menang")
proba_test = model.predict_proba(X_test)[:, idx_pos]
y_pred = np.where(proba_test >= best_t, "Menang", "Kalah")

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, pos_label="Menang", zero_division=0)
rec  = recall_score(y_test, y_pred, pos_label="Menang", zero_division=0)
f1   = f1_score(y_test, y_pred, pos_label="Menang", zero_division=0)
cm   = confusion_matrix(y_test, y_pred, labels=LABELS)

print(f"[TEST][GNB] Acc={acc*100:.2f}% Prec={prec*100:.2f}% Rec={rec*100:.2f}% F1={f1*100:.2f}%\n")
print("Classification report:\n", classification_report(y_test, y_pred, zero_division=0, labels=LABELS, target_names=LABELS))
print("Confusion Matrix:\n", cm)

# ================== SAVE ==================
joblib.dump(model, "model_naivebayes_balanced.pkl")
with open("metrics_nb_balanced.json", "w", encoding="utf-8") as f:
    json.dump({
        "acc_test": float(acc),
        "prec_test": float(prec),
        "rec_test": float(rec),
        "f1_test": float(f1),
        "cm_test": cm.tolist(),
        "cv_acc_train": float(cv_acc),
        "best_threshold": float(best_t),
        "positive_label": "Menang",
        "labels_order": LABELS,
        "features": features
    }, f, ensure_ascii=False, indent=2)

# Simpan test split supaya app.py bisa evaluasi dinamis
joblib.dump({"X_test": X_test, "y_test": y_test}, "test_split_balanced.pkl")

print("\nSaved: model_naivebayes_balanced.pkl, metrics_nb_balanced.json, test_split_balanced.pkl")
