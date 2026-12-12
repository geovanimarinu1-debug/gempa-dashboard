# ============================================================
# geo.py — LABEL GEOGRAFIS PER BLOK (PITA LINTANG), versi deploy
# Sumber: assets/block_geo.csv (pra-hitung) + provinsi_blok.csv opsional
# ============================================================
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from . import config as C

GEO_CSV  = C.ASSETS / "block_geo.csv"
PROV_CSV = C.ASSETS / "provinsi_blok.csv"


def _fmt_lat(v):
    v = float(v)
    return f"{abs(v):.2f}°{'S' if v < 0 else 'N'}"


def _fmt_lon(v):
    v = float(v)
    return f"{abs(v):.2f}°{'W' if v < 0 else 'E'}"


@st.cache_data
def block_geo() -> pd.DataFrame:
    return pd.read_csv(GEO_CSV).set_index("stem")


@st.cache_data
def _provinsi() -> dict:
    if not PROV_CSV.exists():
        return {}
    try:
        t = pd.read_csv(PROV_CSV)
        return dict(zip(t["stem"].astype(str), t["provinsi"].astype(str)))
    except Exception:
        return {}


@st.cache_data
def cells_of_block(stem: str) -> pd.DataFrame:
    """Sebaran sel aktif dari block_geo (rentang) — untuk peta sebaran.
    Versi deploy: baca dari CSV blok (tanpa parquet)."""
    g = block_geo()
    if stem not in g.index or pd.isna(g.loc[stem, "lat_min"]):
        return pd.DataFrame(columns=["lat_grid", "lon_grid"])
    r = g.loc[stem]
    n = int(r["n_lat"])
    lats = np.linspace(r["lat_min"], r["lat_max"], n)
    lons = np.linspace(r["lon_min"], r["lon_max"], int(r["n_lon"]))
    # grid perkiraan (bukan sel eksak — sel eksak ada di CSV validasi)
    la, lo = np.meshgrid(lats, lons, indexing="ij")
    return pd.DataFrame({"lat_grid": la.ravel(), "lon_grid": lo.ravel()})


def band_label(stem, geo=None, prov=None) -> str:
    geo = block_geo() if geo is None else geo
    prov = _provinsi() if prov is None else prov
    if stem not in geo.index or pd.isna(geo.loc[stem, "lat_min"]):
        return f"{stem} — koordinat tidak tersedia"
    r = geo.loc[stem]
    s = (f"{stem} — PITA LINTANG {_fmt_lat(r['lat_min'])}–{_fmt_lat(r['lat_max'])} "
         f"(tinggi {abs(r['lat_max']-r['lat_min']):.1f}°); "
         f"sel aktif tersebar {_fmt_lon(r['lon_min'])}–{_fmt_lon(r['lon_max'])} "
         f"({int(r['n_cells'])} sel)")
    if stem in prov:
        s += f"; provinsi terkait: {prov[stem]}"
    return s


def band_label_short(stem, geo=None, prov=None) -> str:
    geo = block_geo() if geo is None else geo
    prov = _provinsi() if prov is None else prov
    if stem in geo.index and pd.notna(geo.loc[stem, "lat_min"]):
        r = geo.loc[stem]
        base = (f"{stem} (pita {_fmt_lat(r['lat_min'])}–{_fmt_lat(r['lat_max'])}, "
                f"{int(r['n_cells'])} sel)")
        if stem in prov:
            base += f" — {prov[stem]}"
        return base
    return stem