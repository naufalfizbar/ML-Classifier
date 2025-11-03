import os
import gradio as gr
import joblib
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# ===== Paths =====
MODEL_PATH   = "model_naivebayes_balanced.pkl"
METRICS_PATH = "metrics_nb_balanced.json"
SPLIT_PATH   = "test_split_balanced.pkl"
LOGO_PATH    = "logo_mlbb.png"
GUSION_PATH  = "gusion.png"
JULIAN_PATH  = "julian.png"

# ===== Mapping nama -> id =====
ROLE_NAME_TO_ID = {
    "Marksman": 1,
    "Assassin": 2,
    "Fighter": 3,
    "Mage": 4,
    "Tank": 5,
}
TIER_NAME_TO_ID = {
    "Epic": 1,
    "Legend": 2,
    "Mythic": 3,
}

# ===== Load model & metrics =====
model = joblib.load(MODEL_PATH)

try:
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        M = json.load(f)
except FileNotFoundError:
    M = {}

BEST_T   = float(M.get("best_threshold", 0.5))
LABELS   = M.get("labels_order", ["Kalah", "Menang"])
FEATURES = M.get("features", ["Role", "WinRate_Tim", "Avg_KDA", "Tier", "Hero_Combo"])
ACC0     = M.get("acc_test"); PREC0 = M.get("prec_test"); REC0 = M.get("rec_test"); F10 = M.get("f1_test")
CM0      = M.get("cm_test")

# coba load test split buat evaluasi dinamis
try:
    split = joblib.load(SPLIT_PATH)
    X_test, y_test = split["X_test"], split["y_test"]
except Exception:
    X_test, y_test = None, None

# index probabilitas untuk label "Menang"
idx_menang = list(model.classes_).index("Menang")

# ===== util: plot CM =====
def plot_cm(cm, labels=("Kalah","Menang"), title="Confusion Matrix"):
    fig, ax = plt.subplots()
    arr = np.array(cm, dtype=float)
    im = ax.imshow(arr, interpolation="nearest")
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=range(len(labels)), yticks=range(len(labels)),
        xticklabels=labels, yticklabels=labels,
        ylabel="Aktual", xlabel="Prediksi", title=title
    )
    thr = arr.max()/2.0 if arr.size and arr.max() else 0.5
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            ax.text(j, i, int(arr[i, j]), ha="center", va="center",
                    color="white" if arr[i, j] > thr else "black")
    plt.tight_layout()
    return fig

# ===== bangun vektor fitur sesuai urutan FEATURES =====
def build_feature_vector(role_name, winrate_tim, avg_kda, tier_name, hero_combo):
    role_id = ROLE_NAME_TO_ID[role_name]
    tier_id = TIER_NAME_TO_ID[tier_name]
    values = {
        "Role": role_id,                # 1..5
        "Role_Value": 0,                # tidak dipakai, default jika ada
        "WinRate_Tim": float(winrate_tim),
        "Avg_KDA": float(avg_kda),
        "Tier": tier_id,                # 1..3
        "Hero_Combo": int(hero_combo),
    }
    return [[float(values[name]) for name in FEATURES]]

# ===== Prediksi + evaluasi dinamis =====
def prediksi_fn(mode_threshold, thr_manual, role_name, winrate_tim, avg_kda, tier_name, hero_combo):
    t = BEST_T if mode_threshold == "Auto (best)" else float(thr_manual)

    x = build_feature_vector(role_name, winrate_tim, avg_kda, tier_name, hero_combo)
    proba = model.predict_proba(x)[0]
    p_menang = float(proba[idx_menang])
    p_kalah  = 1.0 - p_menang
    pred = "Menang" if p_menang >= t else "Kalah"

    if X_test is not None and y_test is not None:
        proba_test = model.predict_proba(X_test)[:, idx_menang]
        y_pred_test = np.where(proba_test >= t, "Menang", "Kalah")
        acc  = accuracy_score(y_test, y_pred_test)
        prec = precision_score(y_test, y_pred_test, pos_label="Menang", zero_division=0)
        rec  = recall_score(y_test, y_pred_test, pos_label="Menang", zero_division=0)
        f1   = f1_score(y_test, y_pred_test, pos_label="Menang", zero_division=0)
        cm   = confusion_matrix(y_test, y_pred_test, labels=LABELS).tolist()
        fig  = plot_cm(cm, labels=LABELS, title=f"Confusion Matrix (TEST) — t={t:.2f}")
        metrics_text = (
            f"- Accuracy : {acc*100:.2f}%\n"
            f"- Precision: {prec*100:.2f}%\n"
            f"- Recall   : {rec*100:.2f}%\n"
            f"- F1-score : {f1*100:.2f}%"
        )
    else:
        fig = plot_cm(CM0, labels=LABELS, title="Confusion Matrix (TEST, statis)") if CM0 else None
        if ACC0 is not None:
            metrics_text = (
                f"- Accuracy : {ACC0*100:.2f}%\n"
                f"- Precision: {PREC0*100:.2f}%\n"
                f"- Recall   : {REC0*100:.2f}%\n"
                f"- F1-score : {F10*100:.2f}%\n"
                "(Metrik statis dari training — buat file test_split_balanced.pkl agar dinamis)"
            )
        else:
            metrics_text = "- (File metrics tidak ditemukan)"

    md = (
        f"Hasil Prediksi: **{pred}**  "
        f"Threshold dipakai: **{t:.2f}**  "
        f"Probabilitas → **Menang: {p_menang:.3f} | Kalah: {p_kalah:.3f}**\n\n"
        "📊 *Metrik uji (berubah sesuai threshold)*:\n" + metrics_text
    )
    return md, fig

# ===== UI (Blocks) =====
with gr.Blocks(title="Prediksi Kemenangan Mobile Legends — Naive Bayes (Balanced)") as app:
    # Header: Gusion — Logo MLBB — Julian
    with gr.Row(variant="compact"):
        with gr.Column(scale=1, min_width=140):
            if os.path.exists(GUSION_PATH):
                gr.Image(value=GUSION_PATH, show_label=False, interactive=False, height=140)
        with gr.Column(scale=2, min_width=240):
            if os.path.exists(LOGO_PATH):
                gr.Image(value=LOGO_PATH, show_label=False, interactive=False, height=140)
        with gr.Column(scale=1, min_width=140):
            if os.path.exists(JULIAN_PATH):
                gr.Image(value=JULIAN_PATH, show_label=False, interactive=False, height=140)

    gr.Markdown(
        f"**Naive Bayes Predictor (Balanced)**  \n"
        f"Gunakan *Auto (best)* untuk threshold hasil tuning training (**{BEST_T:.2f}**), "
        "atau pilih *Manual* untuk melihat dampaknya ke metrik uji secara langsung."
    )

    with gr.Row():
        with gr.Column():
            mode_threshold = gr.Radio(choices=["Auto (best)", "Manual"], value="Auto (best)", label="Mode Threshold")
            thr_manual = gr.Slider(0.10, 0.95, value=BEST_T, step=0.01, label="Threshold manual (aktif jika mode=Manual)")

            # Role & Tier tampil pakai NAMA (dipetakan ke angka di backend)
            role_name = gr.Dropdown(
                choices=list(ROLE_NAME_TO_ID.keys()), value="Fighter",
                label="Role: Marksman, Assassin, Fighter, Mage, atau Tank"
            )
            winrate_tim = gr.Number(value=60, label="Winrate Tim (%)")
            avg_kda = gr.Number(value=3.0, label="Avg KDA")
            tier_name = gr.Dropdown(
                choices=list(TIER_NAME_TO_ID.keys()), value="Legend",
                label="Tier: Epic, Legend, atau Mythic"
            )
            hero_combo = gr.Radio(choices=[0,1], value=0, label="Hero Combo (0/1)")
            btn = gr.Button("Prediksi", variant="primary")

        with gr.Column():
            out_md = gr.Markdown(label="Hasil & Metrik (dinamis)")
            out_plot = gr.Plot(label="Confusion Matrix (TEST)")

    btn.click(
        fn=prediksi_fn,
        inputs=[mode_threshold, thr_manual, role_name, winrate_tim, avg_kda, tier_name, hero_combo],
        outputs=[out_md, out_plot]
    )

if __name__ == "__main__":
    app.launch()
