# ============================================================
# pages/4_Benchmark.py — versi DEPLOY: baca results_live_v3.csv + test_metrics.json
# ============================================================
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core import config as C

st.set_page_config(page_title="Benchmark — Gempa 7 Hari", page_icon="🥇",
                   layout="wide")

st.title("🥇 Komparasi Model Pembanding")
st.caption("Semua model dilatih & dievaluasi dengan protokol identik: fitur, "
           "normalisasi, split temporal, kalibrasi isotonic di VALIDATION, ambang "
           "di VALIDATION → evaluasi di TEST.")
st.error(
    "⚠️ **Unit label berbeda antar model** — PR-AUC / F1 **tidak bisa dibandingkan "
    "lintas unit** (prevalensi grid-day ≈ 63.6%, cell ≈ 5%). Grafik lintas-unit "
    "sengaja tidak ditampilkan; bandingkan hanya dalam tab unit yang sama.")

BENCH = C.ASSETS / "results_live_v3.csv"
if not BENCH.exists():
    st.error("assets/results_live_v3.csv tidak ada — jalankan "
             "precompute_for_deploy.py di laptop.")
    st.stop()

df = pd.read_csv(BENCH).drop_duplicates(subset=["model", "unit"], keep="last")
for c in ("pr_auc", "roc_auc", "f1_05", "prevalence", "pr_auc_lift",
          "brier_skill"):
    if c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")

# ---------- baris model utama dari test_metrics ----------
tm = C.TEST_METRICS
main_rows = []
if tm.get("pr_auc") is not None:
    main_rows.append({
        "model": "CNN-LSTM-Attention (MODEL UTAMA)", "unit": "grid-day",
        "family": "utama",
        "pr_auc": tm.get("pr_auc"), "roc_auc": tm.get("roc_auc"),
        "pr_auc_lift": tm.get("lift_over_noskill"),
        "prevalence": tm.get("prevalence"),
        "f1_05": tm.get("f1_05"),
        "brier_skill": tm.get("brier_skill_score"),
    })
df = pd.concat([pd.DataFrame(main_rows), df], ignore_index=True) \
        if main_rows else df

# ---------- tabel ----------
st.subheader("Tabel Hasil (per unit)")
show = df[[c for c in ("model", "unit", "pr_auc", "pr_auc_lift", "roc_auc",
                       "prevalence", "f1_05", "brier_skill",
                       "train_minutes") if c in df.columns]]
st.dataframe(show.sort_values(["unit", "pr_auc"],
                               ascending=[True, False]), width="stretch")

st.info(
    "**Catatan penting utk pakar:** baseline **CNN-LSTM** (tanpa attention, "
    "grid-day) mencatat ROC-AUC dan BSS sedikit lebih tinggi daripada model "
    "utama (≈0.802 vs 0.798; ≈0.250 vs 0.234), namun model utama unggul pada "
    "**PR-AUC** (0.864 vs 0.802) dan **lift** — metrik yang lebih relevan untuk "
    "target langka pada horizon 7 hari. Keduanya dievaluasi di test set grid-day "
    "yang sama dengan protokol identik.")

# ---------- panel per unit ----------
st.divider()
st.subheader("Grafik per Unit (apples-to-apples)")
st.caption("Garis putus merah = acuan no-skill unit tsb. "
           "(PR-AUC: prevalensi | F1: prediksi \"selalu positif\")")

units = [u for u in ("grid-day", "cell-day", "cell-seq")
         if (df["unit"] == u).any()]
tabs = st.tabs([f"Unit: {u}" for u in units])

for tab, unit in zip(tabs, units):
    sub = df[df["unit"] == unit].dropna(subset=["pr_auc"]) \
        .sort_values("pr_auc")
    if not len(sub):
        tab.warning(f"Tidak ada model dengan PR-AUC valid di unit {unit}.")
        continue

    prev_u = float(sub["prevalence"].dropna().mean()) \
        if sub["prevalence"].notna().any() else float("nan")
    colors = ["crimson" if "UTAMA" in str(m) else "steelblue"
              for m in sub["model"]]

    fig = go.Figure(go.Bar(x=sub["pr_auc"], y=sub["model"],
                           orientation="h", marker_color=colors))
    if not np.isnan(prev_u):
        fig.add_vline(x=prev_u, line_dash="dash", line_color="red",
                      annotation_text=f"no-skill = prevalensi ({prev_u:.3f})",
                      annotation_position="top")
    fig.update_layout(
        title=f"PR-AUC — unit {unit} (prevalensi unit ≈ {prev_u*100:.1f}%)",
        xaxis_title="PR-AUC", xaxis_range=[0, 1],
        height=max(320, 30 * len(sub) + 70),
        margin=dict(l=10, r=10, t=50, b=10))
    tab.plotly_chart(fig, width="stretch")

    tab.markdown(
        f"**Interpretasi unit {unit}**: lift per model = PR-AUC / prevalensi "
        f"(≈ {prev_u:.3f}). Merah = model utama.")

    if sub["f1_05"].notna().any() and not np.isnan(prev_u):
        always_pos = 2 * prev_u / (1 + prev_u)
        figf = go.Figure(go.Bar(x=sub["f1_05"], y=sub["model"],
                                 orientation="h", marker_color=colors))
        figf.add_vline(x=always_pos, line_dash="dash", line_color="red",
                        annotation_text=f"F1 'selalu positif' = {always_pos:.3f}",
                        annotation_position="top")
        figf.update_layout(
            title=f"F1 @0.5 — unit {unit} (acuan = {always_pos:.3f})",
            xaxis_title="F1", xaxis_range=[0, 1],
            height=max(300, 30 * len(sub) + 70),
            margin=dict(l=10, r=10, t=50, b=10))
        tab.plotly_chart(figf, width="stretch")

st.divider()
st.markdown("### Catatan Unit Label")
st.markdown(
    "- **grid-day** — CNN-LSTM (baseline & model utama): satu prediksi per hari "
    "utk seluruh grid 23×49 (prevalensi ≈ 63.6%)\n"
    "- **cell-day** — Random Forest, XGBoost (prevalensi ≈ 5%)\n"
    "- **cell-seq** — LSTM, GRU, RNN-RF Hybrid (prevalensi ≈ 5%)\n\n"
    "⚠️ F1 \"selalu positif\" grid-day ≈ 0.778 — F1@0.5 model utama di unit ini "
    "(0.759) masih di bawah tebakan naif tersebut karena prevalensinya tinggi. "
    "Itulah alasan grafik lintas-unit tidak ditampilkan.")