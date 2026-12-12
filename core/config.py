# ============================================================
# config.py (DEPLOY — tanpa TensorFlow, tanpa cache, tanpa path lokal)
# Semua sumber data = folder assets/ di repo.
# ============================================================
import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO       = Path(__file__).resolve().parents[1]
ASSETS     = REPO / "assets"
INTERP_DIR = ASSETS / "interpretabilitas"

SEQUENCE_LENGTH = 30
TARGET_HORIZON  = "7 hari"


def _load_json(p, default=None):
    p = Path(p)
    if not p.exists():
        return default or {}
    try:
        return json.loads(p.read_text())
    except Exception:
        return default or {}


# ---------- konfigurasi & metrik ----------
MAIN_RUN      = _load_json(ASSETS / "run_config.json")
MAIN_CFG      = MAIN_RUN.get("config", {})
CONFIG_HASH   = MAIN_RUN.get("config_hash", "unknown")
MAIN_FEATURES = list(MAIN_CFG.get("features", []))

TEST_METRICS      = _load_json(ASSETS / "test_metrics.json")
EVAL_GLOBAL_BASE  = _load_json(ASSETS / "eval_global_baseline.json")
DEFAULT_THRESHOLD = float(TEST_METRICS.get("best_threshold", 0.35))


# ---------- parse rentang tanggal ----------
def _to_ns_one(v):
    if v is None: return None
    if isinstance(v, (int, np.integer)): return int(v)
    if isinstance(v, float): return None if np.isnan(v) else int(v)
    s = str(v).strip()
    if s in ("", "None", "nan", "NaT"): return None
    try: return int(s)
    except ValueError: pass
    t = pd.Timestamp(s)
    if t.tzinfo is not None: t = t.tz_convert("UTC").tz_localize(None)
    return int(t.value)


def parse_range(x):
    if x is None: return (None, None)
    if isinstance(x, str):
        s = x.strip()
        if s[:1] in "([":
            try: x = ast.literal_eval(s)
            except Exception: return (None, None)
        else:
            return (None, _to_ns_one(s))
    if isinstance(x, (list, tuple)) and len(x) == 2:
        return (_to_ns_one(x[0]), _to_ns_one(x[1]))
    return (None, None)


TEST_RANGE = parse_range(MAIN_CFG.get("test_range_iso") or MAIN_CFG.get("test_range"))
VAL_RANGE  = parse_range(MAIN_CFG.get("val_range_iso")  or MAIN_CFG.get("val_range"))


def fmt_date(ns):
    if ns is None:
        return "—"
    return str(pd.Timestamp(int(ns), tz="UTC").date())