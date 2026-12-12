# ============================================================
# app.py — Dashboard Perkiraan Risiko Gempa (Riset) — versi DEPLOY
# Hanya membaca assets/ (hasil pra-hitung). Tanpa TensorFlow.
# ============================================================
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st

st.set_page_config(
    page_title="Perkiraan Risiko Gempa (Riset)",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)

from core import config as C

st.title("🌍 Dashboard Perkiraan Risiko Gempa — Riset")
st.caption(
    f"Model utama **CNN-LSTM-Attention v3** (config `{C.CONFIG_HASH}`) | "
    f"{len(C.MAIN_FEATURES)} kanal fitur | riwayat {C.SEQUENCE_LENGTH} langkah × 3 hari | "
    f"horizon {C.TARGET_HORIZON}"
)

st.success(
    "Gunakan sidebar **Navigate** untuk membuka halaman:\n"
    "- **1_Prediksi** — perkiraan probabilitas per blok (pita lintang) & tanggal\n"
    "- **2_Evaluasi** — metrik global, dalam-blok & pembanding laju historis\n"
    "- **3_Interpretabilitas** — atensi & saliensi (dengan batas interpretasi)\n"
    "- **4_Benchmark** — komparasi model per unit label"
)

st.subheader("Status Sistem")
cols = st.columns(4)
with cols[0]:
    ok = (C.ASSETS / "preds_grid_per_blok.csv").exists()
    st.metric("Data prediksi", "✅ ada" if ok else "❌ hilang")
with cols[1]:
    ok = (C.ASSETS / "eval_per_block.csv").exists()
    st.metric("Evaluasi per blok", "✅ ada" if ok else "❌ hilang")
with cols[2]:
    st.metric("Ambang (dari VALIDATION)", f"{C.DEFAULT_THRESHOLD:.2f}")
with cols[3]:
    st.metric("Periode uji",
              f"{C.fmt_date(C.TEST_RANGE[0])} — {C.fmt_date(C.TEST_RANGE[1])}")

st.divider()

# ---- Disclaimer ----
st.markdown(
    "### ⚠️ Disclaimer\n"
    "Dashboard ini menampilkan keluaran **model riset akademik**, **bukan sistem "
    "peringatan dini gempa**. Probabilitas dihitung dari **riwayat masa lalu saja**, "
    "belum divalidasi pakar seismologi, dan tidak menyertakan data seismik real-time. "
    "Jangan digunakan untuk keputusan evakuasi atau keselamatan jiwa."
)

# ============================================================
# 🌋 INFO DATA — ambang magnitudo & cakupan deret (Poin validasi #2)
# ============================================================
with st.expander("🌋 Info Data: Ambang Magnitudo & Cakupan Deret"):
    st.markdown(
        "- **Kejadian yang dihitung:** gempa dengan magnitudo **≥ 4.9** "
        "(≈ M ≥ 5.0) — ambang pemilihan katalog, disimpulkan dari "
        "distribusi data: maksimum historis kolom magnitudo = 4.9, "
        "tidak ada kejadian di atas maupun di bawah ambang yang "
        "tercatat pada seluruh sel-hari dataset.\n"
        "- **Deret waktu:** **2008-01-31** s.d. **2024-12-23** "
        "(2.058 hari per sel, seragam pada 33 blok/pita lintang) — "
        "batas ketersediaan katalog sumber saat konstruksi dataset, "
        "bukan keputusan statistik per blok.\n"
        "- **Struktur data:** maksimal satu kejadian ≥ ambang per "
        "sel-hari (`magnitude_std` = 0 pada seluruh dataset); sel "
        "tanpa kejadian bernilai 0. Fitur dihitung hanya dari "
        "**riwayat** (hitungan, lag 1–30 hari, rata-rata bergulir "
        "3–30 hari) — tanpa fitur masa depan.\n"
        "- **Anti-kebocoran:** kolom target (`target_event`, "
        "`target_7day`) **tidak termasuk** dalam 26 kanal fitur "
        "model — diverifikasi silang pada konfigurasi model."
    )

# ---- Catatan metodologis ----
with st.expander("Catatan metodologis ringkas"):
    st.markdown(
        "- Satu blok = **satu pita lintang** berisi sel aktif yang tersebar "
        "(bukan wilayah administratif kompak).\n"
        "- Split **temporal**: latih → validasi → uji; ambang & kalibrasi dipilih di "
        "**validasi**, dievaluasi di **uji** (out-of-sample).\n"
        "- Halaman ini menampilkan **hasil pra-hitung** pada periode uji — tidak "
        "menghitung ulang model saat dibuka."
<<<<<<< HEAD
    )
=======
    )
>>>>>>> c080ad6 (perbaikan app.py + halaman interpretabilitas)
