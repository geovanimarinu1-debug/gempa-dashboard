# ============================================================
# pages/1_Prediksi.py — versi DEPLOY: membaca preds_grid_per_blok.csv
# ============================================================
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core import config as C
from core import geo as G

st.set_page_config(page_title="Perkiraan Risiko (Riset) — Gempa 7 Hari",
                   page_icon="🌍", layout="wide")

st.title("🌏 Perkiraan Risiko Gempa (Riset) — 7 Hari")

st.error(
    "⚠️ **BUKAN SISTEM PERINGATAN DINI GEMPA.** "
    "Probabilitas keluaran **model riset akademik** per blok (pita lintang), "
    "dihitung dari **riwayat masa lalu saja** (30 langkah × 3 hari). Belum "
    "divalidasi pakar seismologi; tidak menyertakan data seismik real-time. "
    "Jangan dipakai untuk keputusan evakuasi atau keselamatan jiwa.")

# ---------- muat data pra-hitung ----------
PREDS = C.ASSETS / "preds_grid_per_blok.csv"
EVALB = C.ASSETS / "eval_per_block.csv"
if not PREDS.exists():
    st.error("assets/preds_grid_per_blok.csv tidak ada — jalankan "
             "precompute_for_deploy.py di laptop.")
    st.stop()

@st.cache_data
def load_preds() -> pd.DataFrame:
    df = pd.read_csv(PREDS)
    df["date"] = pd.to_datetime(df["tanggal_ns"], unit="ns").dt.date
    return df.sort_values(["blok", "tanggal_ns"]).reset_index(drop=True)

@st.cache_data
def load_eval() -> pd.DataFrame:
    if not EVALB.exists():
        return pd.DataFrame()
    return pd.read_csv(EVALB)

preds = load_preds()
ev    = load_eval()
geo   = G.block_geo()
stems = sorted(preds["blok"].unique())

# ---------- sidebar ----------
with st.sidebar:
    st.header("Parameter Perkiraan")
    labels = {s: G.band_label_short(s, geo) for s in stems}
    stem = st.selectbox("Blok (pita lintang)", stems, format_func=lambda s: labels[s])

    dsub = preds[preds["blok"] == stem]
    d_lo, d_hi = dsub["date"].min(), dsub["date"].max()
    tgt_date = st.date_input("Tanggal perkiraan", value=d_hi,
                            min_value=d_lo, max_value=d_hi,
                            help=f"DIBATASI ke periode uji: {d_lo} — {d_hi} "
                                 "(hasil pra-hitung; di luarnya data in-sample).")
    threshold = st.slider("Ambang alert", 0.05, 0.95,
                           C.DEFAULT_THRESHOLD, 0.01,
                           help="Ambang agregat VALIDATION — bukan per blok.")
    st.divider()
    st.markdown("**Lokasi blok**")
    st.caption(G.band_label(stem, geo))

# ---------- peta sebaran sel (perkiraan dari rentang pita) ----------
c1, c2 = st.columns([3, 2])
with c1:
    st.subheader(f"Blok `{stem}` — {tgt_date}")
    st.caption(G.band_label(stem, geo))
    cells = G.cells_of_block(stem)
    figm = go.Figure(go.Scatter(
        x=cells["lon_grid"], y=cells["lat_grid"], mode="markers",
        marker=dict(size=8, color="#2a78d6"), name="sel aktif (perkiraan sebaran)"))
    figm.update_layout(height=300, xaxis_title="bujur (°)",
                       yaxis_title="lintang (°)",
                       yaxis=dict(autorange="reversed"),
                       title="Sebaran sel dalam pita (bukan peta bahaya)",
                       margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(figm, width="stretch")

# ---------- hasil utama ----------
row = dsub[dsub["date"] == tgt_date]
if row.empty:
    st.warning(f"Tanggal {tgt_date} tidak tersedia di data pra-hitung blok ini.")
    st.stop()

prob = float(row["prob"].iloc[0])
lab  = row["label_aktual"].iloc[0]
alert = prob >= threshold

with c2:
    st.metric("Probabilitas 7 hari", f"{prob*100:.1f}%",
              delta="ALERT" if alert else "di bawah ambang")
    st.metric("Ambang (agregat VAL)", f"{threshold:.2f}")
    st.metric("Label aktual", "—" if pd.isna(lab) else f"{float(lab):.2f}",
              help="Hanya untuk tanggal yang sudah terjadi (test set).")
    if not ev.empty and (ev["blok"] == stem).any():
        e = ev[ev["blok"] == stem].iloc[0]
        st.metric("Laju historis blok (VAL / TEST)",
                  f"{float(e['laju_val'])*100:.1f}% / "
                  f"{float(e['prevalensi_test'])*100:.1f}%",
                  help="Laju kejadian historis blok — konteks membaca probabilitas.")
    st.progress(min(prob, 1.0), text=f"{prob*100:.1f}%")

with st.expander("📖 Catatan metodologis: pita lintang, ambang, prevalensi",
                expanded=True):
    st.markdown(
        "- **Blok = pita lintang**, bukan wilayah administratif: sel aktif tersebar "
        "membentang puluhan derajat bujur. Probabilitas berlaku untuk **agregat "
        "sel-sel aktif dalam pita**, bukan titik/kota tertentu.\n"
        "- Ambang **global dari VALIDATION**; prevalensi antar pita berbeda hingga "
        "×80-an → pita berlaju rendah nyaris tidak pernah alert meski ada kejadian "
        "(probabilitasnya memang kecil — jujur, tapi \"tidak alert\" ≠ \"aman\").\n"
        "- Perbaikan yang direkomendasikan (di luar cakupan saat ini): ambang & "
        "kalibrasi **per pita**, di-fit di validasi per pita.")

# ---------- riwayat ----------
st.divider()
st.subheader("📈 Riwayat Probabilitas — " + stem)
fig = go.Figure()
fig.add_trace(go.Scatter(x=dsub["date"], y=dsub["prob"], mode="lines",
                         name="probabilitas", line=dict(color="#2a78d6")))
fig.add_hline(y=threshold, line_dash="dash", line_color="red",
              annotation_text=f"ambang {threshold:.2f}")
labm = dsub["label_aktual"] >= 0.5
if labm.any():
    fig.add_trace(go.Scatter(
        x=dsub.loc[labm, "date"], y=dsub.loc[labm, "prob"],
        mode="markers", name="kejadian aktual (≥0.5)",
        marker=dict(color="crimson", size=7)))
fig.update_layout(height=360, xaxis_title="tanggal",
                  yaxis_title="probabilitas", yaxis_range=[0, 1],
                  margin=dict(l=10, r=10, t=30, b=10))
st.plotly_chart(fig, width="stretch")
st.caption("⚠️ Penanda merah = hari berlabel aktual ≥ 0.5. Pada pita berlaju "
           "rendah, penanda bisa muncul saat probabilitas tetap kecil — "
           "keterbatasan ambang global, bukan kegagalan data.")

# ---------- antar blok ----------
st.divider()
st.subheader(f"🗺️ Perbandingan Antar Blok — {tgt_date}")
at_date = preds[preds["date"] == tgt_date]
if not at_date.empty:
    comp = at_date.copy()
    comp["alert"] = comp["prob"] >= threshold
    if not ev.empty:
        comp = comp.merge(ev[["blok", "laju_val", "prevalensi_test"]],
                          on="blok", how="left")
    comp = comp.sort_values("prob", ascending=False)
    n_al = int(comp["alert"].sum())
    st.markdown(f"**{n_al} dari {len(comp)} blok ALERT** pada ambang "
                f"{threshold:.2f} (ambang global — sangat dipengaruhi komposisi "
                "prevalensi antar pita, bukan penanda spesifik wilayah).")

    cA, cB = st.columns([3, 2])
    with cA:
        figb = go.Figure(go.Bar(
            x=comp["prob"], y=comp["blok"], orientation="h",
            marker_color=["crimson" if a else "steelblue" for a in comp["alert"]]))
        figb.add_vline(x=threshold, line_dash="dash", line_color="red")
        figb.update_layout(height=min(700, 22 * len(comp) + 80),
                           xaxis_title="probabilitas", yaxis_title="blok (pita)",
                           xaxis_range=[0, 1],
                           margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(figb, width="stretch")
    with cB:
        show = comp[["blok", "prob", "label_aktual"]].copy()
        if "laju_val" in comp.columns:
            show["laju_val"] = comp["laju_val"]
        show["prob"] = (show["prob"] * 100).round(2)
        if "laju_val" in show.columns:
            show["laju_val"] = (show["laju_val"] * 100).round(2)
        st.dataframe(show.rename(columns={"prob": "prob (%)",
                                          "laju_val": "laju VAL (%)"}),
                     width="stretch", height=480)

st.divider()
st.info("💡 Halaman ini menampilkan **hasil pra-hitung** pada periode uji "
        "(out-of-sample) — tidak menghitung ulang model saat dibuka. "
        "Label aktual hanya muncul untuk tanggal yang sudah terjadi.")