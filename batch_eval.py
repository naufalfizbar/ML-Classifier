import itertools
import pandas as pd
import joblib

# === CONFIG RUANG NILAI ===
ROLE_VALUE = [0, 1]
WINRATE_TIM = [40, 50, 60, 70, 80]      # persen (silakan ubah)
AVG_KDA = [1.5, 2.5, 3.5, 4.5]          # silakan ubah
TIER = [1, 2, 3]                         # 1=Epic, 2=Legend, 3=Mythic
HERO_COMBO = [0, 1]

# === PILIH MODEL ===
MODEL_PATH = "model_naivebayes.pkl"          # tanpa SMOTE
# MODEL_PATH = "model_naivebayes_smote.pkl"  # dengan SMOTE

model = joblib.load(MODEL_PATH)

def to_rows():
    for rv, wr, kda, tier, combo in itertools.product(
        ROLE_VALUE, WINRATE_TIM, AVG_KDA, TIER, HERO_COMBO
    ):
        X = [[rv, wr, kda, tier, combo]]
        pred = model.predict(X)[0]
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(X)[0]
            # asumsikan urutan kelas alphabetic; cari indeks "Menang" / "Kalah"
            classes = list(model.classes_)
            pm = proba[classes.index("Menang")] if "Menang" in classes else None
            pk = proba[classes.index("Kalah")] if "Kalah" in classes else None
        else:
            pm = pk = None
        yield {
            "Role_Value": rv, "WinRate_Tim": wr, "Avg_KDA": kda,
            "Tier": tier, "Hero_Combo": combo,
            "Prediksi": pred, "P_Menang": pm, "P_Kalah": pk
        }

df = pd.DataFrame(to_rows())
out = "grid_results.csv"
df.to_csv(out, index=False)
print(f"Selesai. Disimpan ke {out} dengan {len(df)} baris.")
