# ============================================================
# pages/3_Interpretabilitas.py — versi DEPLOY: baca PNG/CSV pra-hitung
# ============================================================
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.image as pimg  # noqa (tidak dipakai — agar jelas tak perlu TF)
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core import config as C

st.set_page_config(page_title="Interpretabilitas — Gempa 7 Hari",
                   page_icon="🔍", layout="wide")

st.title("🔍 Interpretabilitas Model")

st.warning(
    "**Batas interpretasi (baca dulu):**\n"
    "- Peta **atensi spasial** (`cell_logits`) adalah bobot pooling yang "
    "**dipelajari arsitektur dari data latih** — menunjukkan sel mana yang paling "
    "memengaruhi keluaran model, **bukan** penilaian tingkat kerawanan gempa "
    "geologi suatu wilayah.\n"
    "- **Saliensi gradient×input** pun makna serupa: sensitivitas keluaran "
    "terhadap input, **bukan peta zona rawan** — dan sensitif terhadap skala "
    "fitur.\n"
    "- Karena itu, fitur berskala kecil-berulang (mis. **`day_of_week`**) bisa "
    "tampil tinggi hanya karena **efek skala fitur**, bukan hubungan sebab "
    "fisik. Baca selalu bersama hasil **permutasi fitur**.")

# ---------- peta atensi spasial (dari CSV pra-hitung) ----------
wcsv = C.INTERP_DIR / "atensi_spasial_cell_logits.csv"
wpng = C.INTERP_DIR / "atensi_spasial_cell_logits.png"
if wcsv.exists():
    st.subheader("Bobot pooling spasial internal arsitektur")
    st.caption("Softmax(cell_logits) — bobot per sel grid pada layer "
               "ActivityWeightedPooling; pola yang dipelajari dari data latih "
               "untuk menggabungkan informasi spasial.")
    if wpng.exists():
        st.image(str(wpng), width="stretch")
    else:
        w2d = pd.read_csv(wcsv).values
        fig = go.Figure(go.Heatmap(z=w2d, colorscale="Hot",
                                    colorbar=dict(title="bobot pooling")))
        fig.update_layout(height=380, margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig, width="stretch")
else:
    st.info("Peta atensi spasial belum tersedia (jalankan notebook XAI + "
            "precompute_for_deploy.py di laptop).")

# ---------- hasil XAI CSV ----------
st.divider()
st.subheader("📁 Hasil Analisis Notebook XAI")

INTERP_FILES = {
    "Permutasi fitur per kelompok": "permutasi_fitur.csv",
    "Oklusi jendela waktu": "oklusi_waktu.csv",
    "Saliensi per fitur": "saliensi_fitur.csv",
    "Saliensi per langkah waktu": "saliensi_waktu.csv",
    "Bobot atensi temporal": "atensi_temporal.csv",
}
available = {k: C.INTERP_DIR / v for k, v in INTERP_FILES.items()
             if (C.INTERP_DIR / v).exists()}

if not available:
    st.info("Belum ada hasil XAI di assets/interpretabilitas — jalankan "
            "notebook `interpretabilitas_XAI.ipynb` lalu "
            "precompute_for_deploy.py di laptop.")
else:
    sel = st.selectbox("Pilih hasil", list(available.keys()))
    df = pd.read_csv(available[sel])

    if sel == "Permutasi fitur per kelompok":
        figp = px.bar(df.sort_values("dAUC", ascending=True),
                      x="dAUC", y="kelompok", color="skema",
                      error_x="dAUC_sd", orientation="h",
                      title="ΔAUC saat kelompok fitur diacak (besar = penting)")
        figp.update_layout(height=560, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(figp, width="stretch")

    elif sel == "Oklusi jendela waktu":
        figo = px.bar(df, x="jendela", y="dAUC",
                      title="ΔAUC saat jendela waktu diaburkan")
        st.plotly_chart(figo, width="stretch")

    elif sel == "Saliensi per fitur":
        figs = px.bar(df.sort_values("saliensi", ascending=True).tail(15),
                      x="saliensi", y="fitur", orientation="h",
                      title="15 fitur teratas (gradient × input)")
        st.plotly_chart(figs, width="stretch")
        st.caption("⚠️ Peringatan skala fitur: fitur bernilai kecil-berulang "
                   "(mis. day_of_week) bisa tampil tinggi karena efek skala, "
                   "bukan sebab fisik — validasi silang dengan permutasi fitur.")

    elif sel == "Bobot atensi temporal":
        figa = go.Figure(go.Scatter(x=df["langkah"], y=df["bobot_rata2"],
                                    mode="lines+markers"))
        figa.update_layout(title="Bobot atensi rata-rata per langkah waktu",
                           xaxis_title="langkah relatif", yaxis_title="bobot")
        st.plotly_chart(figa, width="stretch")

    else:
        st.dataframe(df, width="stretch")

# ---------- PNG lain ----------
st.divider()
st.subheader("🖼️ Gambar Hasil (PNG)")
pngs = sorted(C.INTERP_DIR.glob("*.png")) if C.INTERP_DIR.exists() else []
pngs = [p for p in pngs if p.name != "atensi_spasial_cell_logits.png"]
if pngs:
    pick = st.selectbox("Pilih gambar", pngs, format_func=lambda p: p.name)
    st.image(str(pick), width="stretch")
else:
    st.info("Tidak ada PNG lain di folder interpretabilitas.")