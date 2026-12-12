# ============================================================
# pages/2_Evaluasi.py — versi DEPLOY: baca test_metrics.json + eval_per_block.csv
# ============================================================
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core import config as C
from core import geo as G

st.set_page_config(page_title="Evaluasi — Gempa 7 Hari", page_icon="📊",
                   layout="wide")

st.title("📊 Evaluasi Model — Periode Uji")
st.caption(f"Metrik resmi dari berkas hasil uji (config `{C.CONFIG_HASH}`). "
           "Ambang & kalibrasi dipilih di VALIDATION, dievaluasi di TEST "
           "(out-of-sample).")

# ---------- panel global resmi ----------
tm = C.TEST_METRICS
if not tm:
    st.error("assets/test_metrics.json tidak ditemukan.")
    st.stop()

def _card(k, v):
    if isinstance(v, tuple):
        v = f"{v[0]:.4f} — {v[1]:.4f}" if (v[0] is not None and v[1] is not None) else "—"
    elif isinstance(v, float):
        v = f"{v:.4f}"
    else:
        v = str(v)
    return v

cards = {
    "PR-AUC": tm.get("pr_auc"),
    "CI 95%": (tm.get("pr_auc_ci95_low"), tm.get("pr_auc_ci95_high")),
    "Lift over no-skill": tm.get("lift_over_noskill"),
    "ROC-AUC": tm.get("roc_auc"),
    "F1 @0.5": tm.get("f1_05"),
    "Brier": tm.get("brier"),
    "Brier Skill Score": tm.get("brier_skill_score"),
    "Threshold terbaik (VAL)": tm.get("best_threshold"),
}
row1, row2 = st.columns(4), st.columns(4)
for i, (k, v) in enumerate(cards.items()):
    (row1[i] if i < 4 else row2[i - 4]).metric(k, _card(k, v))

with st.expander("Tabel metrik lengkap (resmi)"):
    st.dataframe(pd.DataFrame([(k, _card(k, v)) for k, v in tm.items()],
                              columns=["metrik", "nilai"]), width="stretch")

# ---------- dalam-blok + pembanding ----------
st.divider()
st.subheader("🧭 Metrik Dalam-Blok & Pembanding Laju Historis")
st.warning(
    "**Cara membaca yang benar.** AUC **global** sebagian besar mengukur kemampuan "
    "**membedakan blok (pita) berlaju tinggi vs rendah** — bukan kemampuan "
    "menentukan *hari* berisiko di wilayah yang sama. Untuk itu lihat **AUC "
    "dalam-blok** (≈ 0.5–0.6) dan **pembanding laju historis** di bawah.")

EVALB = C.ASSETS / "eval_per_block.csv"
if not EVALB.exists():
    st.error("assets/eval_per_block.csv tidak ada — jalankan precompute_for_deploy.py.")
    st.stop()

per = pd.read_csv(EVALB)
for c in ("roc_auc", "pr_auc", "f1_05", "brier", "prevalensi_test", "laju_val"):
    if c in per.columns:
        per[c] = pd.to_numeric(per[c], errors="coerce")

gb = C.EVAL_GLOBAL_BASE or {}
glob, base = gb.get("global", {}), gb.get("baseline", {})

c1, c2, c3 = st.columns(3)
c1.metric("AUC global (recompute)", _card("x", glob.get("roc_auc")) if glob.get("roc_auc") is not None else "—",
          delta=f"resmi {tm.get('roc_auc', float('nan')):.4f}" if tm.get("roc_auc") else None,
          delta_color="off")
c2.metric("PR-AUC global (recompute)", _card("x", glob.get("pr_auc")) if glob.get("pr_auc") is not None else "—",
           delta=f"resmi {tm.get('pr_auc', float('nan')):.4f}" if tm.get("pr_auc") else None,
           delta_color="off")
c3.metric("F1@0.5 global (terkalibrasi)",
          f"{glob['f1_05']:.3f}" if glob.get("f1_05") is not None else "—")

st.caption(
    "**Catatan selisih angka kecil** (resmi vs recompute): panel resmi dihitung "
    "notebook utama pada sampel uji tersimpannya; panel recompute dihitung dari "
    "keluaran mentah model pada seluruh tanggal uji ber-riwayat lengkap, dengan "
    "kalibrasi isotonic di-FIT di validasi (protokol benchmark). AUC/PR-AUC tidak "
    "berubah oleh kalibrasi monoton — selisih berasal dari **cakupan tanggal & "
    "agregasi sampel**, bukan metode.")

valid = per.dropna(subset=["roc_auc"])
if len(valid):
    st.markdown(
        f"**AUC dalam-blok:** rata-rata **{valid['roc_auc'].mean():.3f}** "
        f"(median {valid['roc_auc'].median():.3f}; "
        f"{len(valid)} dari {len(per)} blok punya kedua kelas di test — blok "
        "tanpa kejadian tidak bisa dihitung AUC-nya).")

if base.get("roc_auc") is not None and glob.get("roc_auc") is not None:
    st.markdown(
        f"**Pembanding laju historis** ({base.get('deskripsi','laju VALIDATION per blok')}): "
        f"AUC global pembanding = **{base['roc_auc']:.3f}** vs model "
        f"**{glob['roc_auc']:.3f}** → nilai tambah model = "
        f"**{glob['roc_auc'] - base['roc_auc']:+.3f}** AUC.")

geo = G.block_geo()
per["label"] = per["blok"].map(lambda s: G.band_label_short(s, geo))

st.dataframe(
    per[["blok", "label", "n", "positif", "prevalensi_test", "laju_val",
         "roc_auc", "pr_auc", "f1_05", "brier"]]
        .round(4).sort_values("roc_auc", ascending=False),
    width="stretch", height=440)
st.caption("`roc_auc` = dalam-blok (hari berisiko vs tidak, DI PITA YANG SAMA). "
           "`laju_val` = laju historis validasi (pembanding per blok).")

st.divider()
st.subheader("Interpretasi Ringkas")
st.markdown(
    f"- **PR-AUC global = {tm.get('pr_auc'):.3f}** vs no-skill "
    f"{tm.get('prevalence'):.3f} (lift {tm.get('lift_over_noskill'):.2f}×) — "
    "artinya: model **membedakan blok (pita) berlaju tinggi dari rendah secara "
    "agregat** — bukan bahwa ia akurat menentukan hari berisiko.\n"
    f"- Kemampuan menentukan **hari** berisiko di pita yang sama jauh lebih "
    f"terbatas: AUC dalam-blok rata-rata "
    f"**{valid['roc_auc'].mean():.3f}**.\n"
    f"- **BSS = {tm.get('brier_skill_score'):+.3f}** — kalibrasi lebih baik dari "
    "tebakan naif; tetap bukan pengganti pertimbangan pakar.")