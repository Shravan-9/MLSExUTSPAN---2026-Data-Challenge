# src/baseline_left_right_v6.py
"""
Baseline Left-Right Model v6 (MEDIUM-RISK, guarded dual-model)

Idea:
- Train a SAFE model (v3-ish features, no body-frame normalization)
- Train a FANCY model (v4/v5-style body-frame normalization + release-window features)
- Use guardrails to prevent catastrophic shots:
  - if normalization fails -> use SAFE
  - if |FANCY - SAFE| too large -> fallback/blend using threshold learned from CV
  - if final scaled pred saturates to exactly 0 or 1 -> use SAFE

Outputs:
- submissions/input/left-right/baseline_left_right_v6.csv


NEW (safe): --mode train|oof
- train: unchanged behavior (writes submission + cv summary)
- oof: writes outputs/oof/left_right_v6__oof.csv (OOF preds + residuals + guardrail flags) and exits (no submission)
"""

import ast
import argparse
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold, KFold
from sklearn.metrics import mean_squared_error
from sklearn.ensemble import HistGradientBoostingRegressor


# -----------------------------
# Paths
# -----------------------------
# -----------------------------
# Paths (shared across all LEFT_RIGHT scripts)
# -----------------------------
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent   # repo root (because script is in src/)
DATA_DIR = BASE_DIR / "data"
OUT_DIR  = BASE_DIR / "outputs"
SUB_DIR  = BASE_DIR / "submissions"
OOF_DIR  = OUT_DIR / "oof"

DATA_PATH = DATA_DIR / "train.csv"
TEST_PATH = DATA_DIR / "test.csv"
DOM_HAND_PATH = OUT_DIR / "dominant_hand_by_participant.csv"

OUT_DIR.mkdir(exist_ok=True)
SUB_DIR.mkdir(exist_ok=True)
OOF_DIR.mkdir(parents=True, exist_ok=True)


# -----------------------------
# Constants
# -----------------------------
RANDOM_STATE = 42

N_RESAMPLE = 60
LATE_FRAC = 0.25

# body-frame guardrails
MIN_SHOULDER_WIDTH = 1e-3
MAX_ROT_DEG = 35.0

# release window
REL_PRE = 6
REL_POST = 6

# Model grids (small, fast)
RIDGE_ALPHA_GRID = [0.3, 1.0, 3.0, 10.0]
HGB_GRID = [
    {"max_depth": 3, "learning_rate": 0.06, "max_iter": 260, "min_samples_leaf": 20},
    {"max_depth": 3, "learning_rate": 0.08, "max_iter": 220, "min_samples_leaf": 20},
    {"max_depth": 4, "learning_rate": 0.06, "max_iter": 260, "min_samples_leaf": 25},
]

# Ensemble blend inside each model
W_RIDGE = 0.5

# Guardrail fallback blend (when too different)
W_SAFE_FALLBACK = 0.85


# -----------------------------
# Utils
# -----------------------------
def parse_list(cell):
    """Parse list-like string into np.array(float). Median-impute NaNs within the sequence."""
    if cell is None or (isinstance(cell, float) and np.isnan(cell)):
        return np.array([], dtype=float)

    s = str(cell).replace("nan", "None").replace("NaN", "None")
    try:
        arr = ast.literal_eval(s)
        arr = np.array([np.nan if v is None else v for v in arr], dtype=float)
    except Exception:
        return np.array([], dtype=float)

    if arr.size == 0:
        return arr

    if np.isnan(arr).any():
        valid = arr[~np.isnan(arr)]
        if valid.size == 0:
            return np.array([], dtype=float)
        arr[np.isnan(arr)] = np.median(valid)

    return arr


def resample_1d(x: np.ndarray, n: int = N_RESAMPLE) -> np.ndarray:
    """Linear resample to length n."""
    if x is None or len(x) < 2:
        return np.array([], dtype=float)
    t_old = np.linspace(0.0, 1.0, len(x))
    t_new = np.linspace(0.0, 1.0, n)
    return np.interp(t_new, t_old, x).astype(float)


def _late_window(x: np.ndarray) -> np.ndarray:
    k0 = int((1.0 - LATE_FRAC) * len(x))
    return x[k0:]


def safe_stat(x, fn, default=np.nan):
    try:
        return float(fn(x))
    except Exception:
        return float(default)


def seq_features(x: np.ndarray, prefix: str) -> dict:
    """Global + velocity + smoothness + late window features."""
    keys = [
        "mean","std","min","max","range","t_peak",
        "vel_mean","vel_std","vel_max",
        "acc_mean","acc_max",
        "smoothness",
        "late_mean","late_std","late_min","late_max","late_range",
        "late_vel_mean","late_vel_max",
        "late_slope"
    ]
    if x is None or len(x) < 8:
        return {f"{prefix}_{k}": np.nan for k in keys}

    feats = {}
    feats[f"{prefix}_mean"] = safe_stat(x, np.mean)
    feats[f"{prefix}_std"] = safe_stat(x, np.std)
    feats[f"{prefix}_min"] = safe_stat(x, np.min)
    feats[f"{prefix}_max"] = safe_stat(x, np.max)
    feats[f"{prefix}_range"] = safe_stat(x, lambda z: np.max(z) - np.min(z))
    feats[f"{prefix}_t_peak"] = float(np.argmax(x) / (len(x) - 1))

    dx = np.diff(x)
    adx = np.abs(dx)
    feats[f"{prefix}_vel_mean"] = safe_stat(adx, np.mean, 0.0)
    feats[f"{prefix}_vel_std"] = safe_stat(adx, np.std, 0.0)
    feats[f"{prefix}_vel_max"] = safe_stat(adx, np.max, 0.0)

    ddx = np.diff(x, n=2)
    addx = np.abs(ddx)
    feats[f"{prefix}_acc_mean"] = safe_stat(addx, np.mean, 0.0)
    feats[f"{prefix}_acc_max"] = safe_stat(addx, np.max, 0.0)

    feats[f"{prefix}_smoothness"] = safe_stat(ddx**2, np.mean, 0.0) if ddx.size else 0.0

    late = _late_window(x)
    feats[f"{prefix}_late_mean"] = safe_stat(late, np.mean)
    feats[f"{prefix}_late_std"] = safe_stat(late, np.std)
    feats[f"{prefix}_late_min"] = safe_stat(late, np.min)
    feats[f"{prefix}_late_max"] = safe_stat(late, np.max)
    feats[f"{prefix}_late_range"] = safe_stat(late, lambda z: np.max(z) - np.min(z))

    dlate = np.diff(late)
    adlate = np.abs(dlate)
    feats[f"{prefix}_late_vel_mean"] = safe_stat(adlate, np.mean, 0.0) if adlate.size else 0.0
    feats[f"{prefix}_late_vel_max"] = safe_stat(adlate, np.max, 0.0) if adlate.size else 0.0

    if len(late) >= 8:
        t = np.linspace(0.0, 1.0, len(late))
        slope = np.polyfit(t, late, 1)[0]
        feats[f"{prefix}_late_slope"] = float(slope)
    else:
        feats[f"{prefix}_late_slope"] = np.nan

    return feats


def fft_features(x: np.ndarray, prefix: str) -> dict:
    keys = ["fft_energy", "fft_low_high_ratio", "fft_dom_freq"]
    if x is None or len(x) < 8:
        return {f"{prefix}_{k}": np.nan for k in keys}

    xd = x - np.mean(x)
    spec = np.fft.rfft(xd)
    mag2 = (np.abs(spec) ** 2)

    energy = float(np.sum(mag2))
    if energy <= 0:
        return {
            f"{prefix}_fft_energy": 0.0,
            f"{prefix}_fft_low_high_ratio": 0.0,
            f"{prefix}_fft_dom_freq": 0.0,
        }

    k = len(mag2)
    cut = max(1, k // 3)
    low = float(np.sum(mag2[:cut]))
    high = float(np.sum(mag2[cut:])) if k > cut else 0.0
    ratio = float(low / (high + 1e-9))

    start = 1 if k > 1 else 0
    dom = int(np.argmax(mag2[start:]) + start)
    dom_norm = float(dom / max(1, (k - 1)))

    return {
        f"{prefix}_fft_energy": energy,
        f"{prefix}_fft_low_high_ratio": ratio,
        f"{prefix}_fft_dom_freq": dom_norm,
    }


def xcorr_lag(a: np.ndarray, b: np.ndarray, prefix: str) -> dict:
    keys = ["lag_maxcorr", "maxcorr"]
    if a is None or b is None or len(a) < 8 or len(b) < 8 or len(a) != len(b):
        return {f"{prefix}_{k}": np.nan for k in keys}

    aa = a - np.mean(a)
    bb = b - np.mean(b)
    na = np.linalg.norm(aa)
    nb = np.linalg.norm(bb)
    if na == 0 or nb == 0:
        return {f"{prefix}_lag_maxcorr": 0.0, f"{prefix}_maxcorr": 0.0}

    aa = aa / na
    bb = bb / nb

    corr = np.correlate(aa, bb, mode="full")
    idx = int(np.argmax(corr))
    lag = idx - (len(a) - 1)
    lag_norm = float(lag / max(1, (len(a) - 1)))
    maxcorr = float(np.max(corr))

    return {f"{prefix}_lag_maxcorr": lag_norm, f"{prefix}_maxcorr": maxcorr}


def median_impute_df(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    for c in X.columns:
        if X[c].isna().any():
            X[c] = X[c].fillna(X[c].median())
    return X


def clip_rotation(theta_rad: float) -> float:
    max_rad = np.deg2rad(MAX_ROT_DEG)
    return float(np.clip(theta_rad, -max_rad, max_rad))


def compute_release_index(wrist_x: np.ndarray, wrist_y: np.ndarray) -> int:
    if wrist_x is None or wrist_y is None or len(wrist_x) < 10 or len(wrist_y) < 10:
        return max(0, min(N_RESAMPLE - 1, int(0.8 * N_RESAMPLE)))

    dx = np.diff(wrist_x)
    dy = np.diff(wrist_y)
    sp = np.sqrt(dx * dx + dy * dy)

    if np.all(~np.isfinite(sp)) or sp.size == 0:
        return max(0, min(N_RESAMPLE - 1, int(0.8 * N_RESAMPLE)))

    k0 = int(0.4 * len(sp))
    idx = int(np.argmax(sp[k0:]) + k0)
    return max(0, min(N_RESAMPLE - 1, idx))


def window_slice(x: np.ndarray, idx: int, pre: int, post: int) -> np.ndarray:
    if x is None or len(x) == 0:
        return np.array([], dtype=float)
    i0 = max(0, idx - pre)
    i1 = min(len(x), idx + post + 1)
    return x[i0:i1]


def window_features(x: np.ndarray, prefix: str) -> dict:
    keys = ["w_mean","w_std","w_min","w_max","w_range","w_slope","w_vel_mean","w_vel_max"]
    if x is None or len(x) < 6:
        return {f"{prefix}_{k}": np.nan for k in keys}

    feats = {}
    feats[f"{prefix}_w_mean"] = safe_stat(x, np.mean)
    feats[f"{prefix}_w_std"]  = safe_stat(x, np.std)
    feats[f"{prefix}_w_min"]  = safe_stat(x, np.min)
    feats[f"{prefix}_w_max"]  = safe_stat(x, np.max)
    feats[f"{prefix}_w_range"]= safe_stat(x, lambda z: np.max(z) - np.min(z))

    t = np.linspace(0.0, 1.0, len(x))
    slope = np.polyfit(t, x, 1)[0] if len(x) >= 6 else np.nan
    feats[f"{prefix}_w_slope"] = float(slope) if np.isfinite(slope) else np.nan

    dx = np.diff(x)
    adx = np.abs(dx)
    feats[f"{prefix}_w_vel_mean"] = safe_stat(adx, np.mean, 0.0) if adx.size else 0.0
    feats[f"{prefix}_w_vel_max"]  = safe_stat(adx, np.max, 0.0) if adx.size else 0.0
    return feats


# -----------------------------
# Feature extraction
# -----------------------------
DOM_JOINTS = ["wrist", "elbow", "shoulder"]
ASYM_JOINTS = ["wrist", "shoulder", "hip", "ankle"]
REL_PAIRS = [("wrist", "shoulder"), ("elbow", "shoulder"), ("wrist", "elbow")]


def extract_features_safe(df: pd.DataFrame, dom_hand_map: dict) -> pd.DataFrame:
    rows = []

    for _, row in df.iterrows():
        pid = int(row["participant_id"])
        dom = dom_hand_map.get(pid, "right")
        D = "right" if dom == "right" else "left"
        N = "left" if dom == "right" else "right"

        feats = {"participant_id": pid}
        dom_xy = {}

        for j in DOM_JOINTS:
            x = resample_1d(parse_list(row.get(f"{D}_{j}_x")))
            y = resample_1d(parse_list(row.get(f"{D}_{j}_y")))
            dom_xy[(j, "x")] = x
            dom_xy[(j, "y")] = y

            feats.update(seq_features(x, prefix=f"dom_{j}_x"))
            feats.update(seq_features(y, prefix=f"dom_{j}_y"))

            mag = np.sqrt(x**2 + y**2) if len(x) == N_RESAMPLE and len(y) == N_RESAMPLE else np.array([], dtype=float)
            feats.update(seq_features(mag, prefix=f"dom_{j}_mag"))

            feats.update(fft_features(x, prefix=f"dom_{j}_x"))
            feats.update(fft_features(y, prefix=f"dom_{j}_y"))

        for j in ["wrist", "shoulder"]:
            xN = resample_1d(parse_list(row.get(f"{N}_{j}_x")))
            yN = resample_1d(parse_list(row.get(f"{N}_{j}_y")))
            feats.update(seq_features(xN, prefix=f"nondom_{j}_x"))
            feats.update(seq_features(yN, prefix=f"nondom_{j}_y"))
            feats.update(fft_features(xN, prefix=f"nondom_{j}_x"))
            feats.update(fft_features(yN, prefix=f"nondom_{j}_y"))

        for j in ASYM_JOINTS:
            xr = resample_1d(parse_list(row.get(f"right_{j}_x")))
            xl = resample_1d(parse_list(row.get(f"left_{j}_x")))
            yr = resample_1d(parse_list(row.get(f"right_{j}_y")))
            yl = resample_1d(parse_list(row.get(f"left_{j}_y")))

            ax = xr - xl if len(xr) == N_RESAMPLE and len(xl) == N_RESAMPLE else np.array([], dtype=float)
            ay = yr - yl if len(yr) == N_RESAMPLE and len(yl) == N_RESAMPLE else np.array([], dtype=float)
            amag = np.sqrt(ax**2 + ay**2) if len(ax) == N_RESAMPLE and len(ay) == N_RESAMPLE else np.array([], dtype=float)

            feats.update(seq_features(ax, prefix=f"{j}_x_asym_seq"))
            feats.update(seq_features(ay, prefix=f"{j}_y_asym_seq"))
            feats.update(seq_features(amag, prefix=f"{j}_mag_asym_seq"))
            feats.update(fft_features(ax, prefix=f"{j}_x_asym"))
            feats.update(fft_features(ay, prefix=f"{j}_y_asym"))

            if j == "wrist":
                feats.update(xcorr_lag(xr, xl, prefix="wrist_x_r_l"))
                feats.update(xcorr_lag(yr, yl, prefix="wrist_y_r_l"))

        for a, b in REL_PAIRS:
            xa = dom_xy.get((a, "x"), np.array([], dtype=float))
            xb = dom_xy.get((b, "x"), np.array([], dtype=float))
            ya = dom_xy.get((a, "y"), np.array([], dtype=float))
            yb = dom_xy.get((b, "y"), np.array([], dtype=float))

            rx = xa - xb if len(xa) == N_RESAMPLE and len(xb) == N_RESAMPLE else np.array([], dtype=float)
            ry = ya - yb if len(ya) == N_RESAMPLE and len(yb) == N_RESAMPLE else np.array([], dtype=float)

            feats.update(seq_features(rx, prefix=f"dom_rel_{a}_{b}_x"))
            feats.update(seq_features(ry, prefix=f"dom_rel_{a}_{b}_y"))
            feats.update(fft_features(rx, prefix=f"dom_rel_{a}_{b}_x"))
            feats.update(fft_features(ry, prefix=f"dom_rel_{a}_{b}_y"))

            if (a, b) == ("wrist", "shoulder") and len(xa) == N_RESAMPLE and len(xb) == N_RESAMPLE:
                feats.update(xcorr_lag(xa, xb, prefix="dom_wrist_vs_shoulder_x"))
            if (a, b) == ("wrist", "shoulder") and len(ya) == N_RESAMPLE and len(yb) == N_RESAMPLE:
                feats.update(xcorr_lag(ya, yb, prefix="dom_wrist_vs_shoulder_y"))

        rows.append(feats)

    X = pd.DataFrame(rows)
    pid = X["participant_id"].astype(int)
    X = X.drop(columns=["participant_id"])

    X = median_impute_df(X)
    X["__pid__"] = pid.values
    return X


def extract_features_fancy(df: pd.DataFrame, dom_hand_map: dict) -> pd.DataFrame:
    rows = []

    for _, row in df.iterrows():
        pid = int(row["participant_id"])
        dom = dom_hand_map.get(pid, "right")
        D = "right" if dom == "right" else "left"
        N = "left" if dom == "right" else "right"

        feats = {"participant_id": pid}

        mid_x = resample_1d(parse_list(row.get("mid_hip_x")))
        mid_y = resample_1d(parse_list(row.get("mid_hip_y")))

        ls_x = resample_1d(parse_list(row.get("left_shoulder_x")))
        ls_y = resample_1d(parse_list(row.get("left_shoulder_y")))
        rs_x = resample_1d(parse_list(row.get("right_shoulder_x")))
        rs_y = resample_1d(parse_list(row.get("right_shoulder_y")))

        norm_ok = True
        if any(len(a) != N_RESAMPLE for a in [mid_x, mid_y, ls_x, ls_y, rs_x, rs_y]):
            norm_ok = False

        if norm_ok:
            sw = np.sqrt((rs_x - ls_x) ** 2 + (rs_y - ls_y) ** 2)
            sw_med = float(np.median(sw))
            if not np.isfinite(sw_med) or sw_med < MIN_SHOULDER_WIDTH:
                norm_ok = False
                sw_med = MIN_SHOULDER_WIDTH

            ang = np.arctan2((rs_y - ls_y), (rs_x - ls_x))
            ang_med = float(np.median(ang))
            if not np.isfinite(ang_med):
                norm_ok = False
                ang_med = 0.0
            ang_med = clip_rotation(ang_med)
        else:
            sw_med = MIN_SHOULDER_WIDTH
            ang_med = 0.0

        feats["norm_ok"] = float(norm_ok)
        feats["sw_med"] = float(sw_med)
        feats["ang_med"] = float(ang_med)

        def to_body(x_raw, y_raw):
            x = resample_1d(parse_list(row.get(x_raw)))
            y = resample_1d(parse_list(row.get(y_raw)))
            if len(x) != N_RESAMPLE or len(y) != N_RESAMPLE or not norm_ok:
                return np.array([], dtype=float), np.array([], dtype=float)

            xc = x - mid_x
            yc = y - mid_y

            xc = xc / sw_med
            yc = yc / sw_med

            c = np.cos(-ang_med)
            s = np.sin(-ang_med)
            xr = c * xc - s * yc
            yr = s * xc + c * yc
            return xr.astype(float), yr.astype(float)

        dom_xy = {}
        for j in DOM_JOINTS:
            xB, yB = to_body(f"{D}_{j}_x", f"{D}_{j}_y")
            dom_xy[(j, "x")] = xB
            dom_xy[(j, "y")] = yB

            feats.update(seq_features(xB, prefix=f"bdom_{j}_x"))
            feats.update(seq_features(yB, prefix=f"bdom_{j}_y"))
            mag = np.sqrt(xB**2 + yB**2) if len(xB) == N_RESAMPLE and len(yB) == N_RESAMPLE else np.array([], dtype=float)
            feats.update(seq_features(mag, prefix=f"bdom_{j}_mag"))

        for j in ["wrist", "shoulder"]:
            xB, yB = to_body(f"{N}_{j}_x", f"{N}_{j}_y")
            feats.update(seq_features(xB, prefix=f"bnondom_{j}_x"))
            feats.update(seq_features(yB, prefix=f"bnondom_{j}_y"))

        if len(dom_xy.get(("wrist","x"), [])) == N_RESAMPLE:
            wx, wy = dom_xy[("wrist","x")], dom_xy[("wrist","y")]
            ex, ey = dom_xy.get(("elbow","x"), np.array([], dtype=float)), dom_xy.get(("elbow","y"), np.array([], dtype=float))
            sx, sy = dom_xy.get(("shoulder","x"), np.array([], dtype=float)), dom_xy.get(("shoulder","y"), np.array([], dtype=float))

            if len(ex) == N_RESAMPLE and len(ey) == N_RESAMPLE:
                d_we = np.sqrt((wx-ex)**2 + (wy-ey)**2)
                feats["dist_we_var"] = float(np.var(d_we))
                feats.update(seq_features(d_we, prefix="dist_we"))
            else:
                feats["dist_we_var"] = np.nan

            if len(sx) == N_RESAMPLE and len(sy) == N_RESAMPLE:
                d_ws = np.sqrt((wx-sx)**2 + (wy-sy)**2)
                feats["dist_ws_var"] = float(np.var(d_ws))
                feats.update(seq_features(d_ws, prefix="dist_ws"))
            else:
                feats["dist_ws_var"] = np.nan
        else:
            feats["dist_we_var"] = np.nan
            feats["dist_ws_var"] = np.nan

        wx = dom_xy.get(("wrist","x"), np.array([], dtype=float))
        wy = dom_xy.get(("wrist","y"), np.array([], dtype=float))
        rel_idx = compute_release_index(wx, wy)
        feats["rel_idx_norm"] = float(rel_idx / max(1, (N_RESAMPLE - 1)))

        for j in ["wrist","elbow","shoulder"]:
            xj = dom_xy.get((j,"x"), np.array([], dtype=float))
            yj = dom_xy.get((j,"y"), np.array([], dtype=float))

            xw = window_slice(xj, rel_idx, REL_PRE, REL_POST)
            yw = window_slice(yj, rel_idx, REL_PRE, REL_POST)
            feats.update(window_features(xw, prefix=f"rel_{j}_x"))
            feats.update(window_features(yw, prefix=f"rel_{j}_y"))

        rows.append(feats)

    X = pd.DataFrame(rows)
    pid = X["participant_id"].astype(int)
    X = X.drop(columns=["participant_id"])

    X = median_impute_df(X)
    X["__pid__"] = pid.values
    return X


# -----------------------------
# Modeling helpers
# -----------------------------
def _fit_predict_resid_models(X_tr, y_tr_resid, X_va, ridge_alpha, hgb_params):
    ridge = Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=ridge_alpha, random_state=RANDOM_STATE))
    ])
    ridge.fit(X_tr, y_tr_resid)
    pred_r = ridge.predict(X_va)

    hgb = HistGradientBoostingRegressor(random_state=RANDOM_STATE, **hgb_params)
    hgb.fit(X_tr, y_tr_resid)
    pred_h = hgb.predict(X_va)

    return W_RIDGE * pred_r + (1.0 - W_RIDGE) * pred_h


def tune_model(X: pd.DataFrame, y: np.ndarray, pids: np.ndarray, label: str):
    X_feat = X.drop(columns=["__pid__"]).copy()

    gkf = GroupKFold(n_splits=min(5, len(np.unique(pids))))
    kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    results = []
    for alpha in RIDGE_ALPHA_GRID:
        for hgb_params in HGB_GRID:
            group_mses, kfold_mses = [], []

            for tr, va in gkf.split(X_feat, y, groups=pids):
                means = pd.Series(y[tr]).groupby(pids[tr]).mean()
                global_mean = float(np.mean(y[tr]))

                y_tr_resid = y[tr] - np.array([float(means.get(pid, global_mean)) for pid in pids[tr]])
                pred_resid = _fit_predict_resid_models(
                    X_feat.iloc[tr], y_tr_resid, X_feat.iloc[va],
                    ridge_alpha=alpha,
                    hgb_params=hgb_params
                )
                mean_va = np.array([float(means.get(pid, global_mean)) for pid in pids[va]])
                pred = pred_resid + mean_va
                group_mses.append(mean_squared_error(y[va], pred))

            for tr, va in kf.split(X_feat):
                means = pd.Series(y[tr]).groupby(pids[tr]).mean()
                global_mean = float(np.mean(y[tr]))

                y_tr_resid = y[tr] - np.array([float(means.get(pid, global_mean)) for pid in pids[tr]])
                pred_resid = _fit_predict_resid_models(
                    X_feat.iloc[tr], y_tr_resid, X_feat.iloc[va],
                    ridge_alpha=alpha,
                    hgb_params=hgb_params
                )
                mean_va = np.array([float(means.get(pid, global_mean)) for pid in pids[va]])
                pred = pred_resid + mean_va
                kfold_mses.append(mean_squared_error(y[va], pred))

            results.append({
                "model": label,
                "ridge_alpha": alpha,
                "hgb_params": str(hgb_params),
                "groupkfold_mse_mean": float(np.mean(group_mses)),
                "groupkfold_mse_std": float(np.std(group_mses)),
                "kfold_mse_mean": float(np.mean(kfold_mses)),
                "kfold_mse_std": float(np.std(kfold_mses)),
            })

    df = pd.DataFrame(results).sort_values("groupkfold_mse_mean")
    best = df.iloc[0]
    best_alpha = float(best["ridge_alpha"])
    best_hgb = ast.literal_eval(best["hgb_params"])
    return best_alpha, best_hgb, df


def fit_final_models(X: pd.DataFrame, y: np.ndarray, pids: np.ndarray, alpha: float, hgb_params: dict):
    X_feat = X.drop(columns=["__pid__"]).copy()

    means = pd.Series(y).groupby(pids).mean()
    global_mean = float(np.mean(y))
    y_resid = y - np.array([float(means.get(pid, global_mean)) for pid in pids])

    ridge = Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=alpha, random_state=RANDOM_STATE))
    ])
    ridge.fit(X_feat, y_resid)

    hgb = HistGradientBoostingRegressor(random_state=RANDOM_STATE, **hgb_params)
    hgb.fit(X_feat, y_resid)

    return ridge, hgb, means, global_mean


def predict_with_resid_models(X: pd.DataFrame, ridge, hgb, means, global_mean, pids: np.ndarray):
    X_feat = X.drop(columns=["__pid__"]).copy()
    pred_resid = W_RIDGE * ridge.predict(X_feat) + (1.0 - W_RIDGE) * hgb.predict(X_feat)
    mean_add = np.array([float(means.get(pid, global_mean)) for pid in pids])
    return pred_resid + mean_add


# -----------------------------
# Threshold learning for guardrail (train OOF)
# -----------------------------
def learn_disagreement_threshold(train_safe, train_fancy, y, pids, alpha_safe, hgb_safe, alpha_fancy, hgb_fancy):
    Xs = train_safe.drop(columns=["__pid__"]).copy()
    Xf = train_fancy.drop(columns=["__pid__"]).copy()

    gkf = GroupKFold(n_splits=min(5, len(np.unique(pids))))
    oof_safe = np.zeros(len(y), dtype=float)
    oof_fancy = np.zeros(len(y), dtype=float)

    for tr, va in gkf.split(Xs, y, groups=pids):
        ridge_s, hgb_s, means_s, gm_s = fit_final_models(train_safe.iloc[tr], y[tr], pids[tr], alpha_safe, hgb_safe)
        oof_safe[va] = predict_with_resid_models(train_safe.iloc[va], ridge_s, hgb_s, means_s, gm_s, pids[va])

        ridge_f, hgb_f, means_f, gm_f = fit_final_models(train_fancy.iloc[tr], y[tr], pids[tr], alpha_fancy, hgb_fancy)
        oof_fancy[va] = predict_with_resid_models(train_fancy.iloc[va], ridge_f, hgb_f, means_f, gm_f, pids[va])

    abs_diff = np.abs(oof_fancy - oof_safe)
    thr = float(np.quantile(abs_diff, 0.99))
    return thr, abs_diff, oof_safe, oof_fancy


# -----------------------------
# v6 OOF runner (final guarded system)
# -----------------------------
def run_oof_v6(train_df, X_safe, X_fancy, y, pids, alpha_s, hgb_s, alpha_f, hgb_f, thr):
    gkf = GroupKFold(n_splits=min(5, len(np.unique(pids))))
    n = len(y)

    oof_final = np.full(n, np.nan, dtype=float)
    oof_safe = np.full(n, np.nan, dtype=float)
    oof_fancy = np.full(n, np.nan, dtype=float)
    oof_norm_ok = np.full(n, np.nan, dtype=float)
    oof_absdiff = np.full(n, np.nan, dtype=float)
    oof_fallback = np.full(n, np.nan, dtype=float)  # 1 if fallback used
    oof_sat = np.full(n, np.nan, dtype=float)       # 1 if saturation replaced

    for fold, (tr, va) in enumerate(gkf.split(X_safe.drop(columns=["__pid__"]), y, groups=pids), start=1):
        # fit SAFE on fold
        ridge_s, hgb_s_fit, means_s, gm_s = fit_final_models(X_safe.iloc[tr], y[tr], pids[tr], alpha_s, hgb_s)
        pred_safe = predict_with_resid_models(X_safe.iloc[va], ridge_s, hgb_s_fit, means_s, gm_s, pids[va])

        # fit FANCY on fold
        ridge_f, hgb_f_fit, means_f, gm_f = fit_final_models(X_fancy.iloc[tr], y[tr], pids[tr], alpha_f, hgb_f)
        pred_fancy = predict_with_resid_models(X_fancy.iloc[va], ridge_f, hgb_f_fit, means_f, gm_f, pids[va])

        # guardrails (same as test-time)
        norm_ok = X_fancy.iloc[va].get("norm_ok", pd.Series(np.ones(len(va), dtype=float))).values.astype(float)
        abs_df = np.abs(pred_fancy - pred_safe)
        use_fancy = (norm_ok > 0.5) & (abs_df <= thr)

        pred_final = pred_fancy.copy()
        fallback_mask = ~use_fancy
        pred_final[fallback_mask] = (W_SAFE_FALLBACK * pred_safe[fallback_mask] +
                                     (1.0 - W_SAFE_FALLBACK) * pred_fancy[fallback_mask])

        # saturation guardrail in scaled space
        scaled = np.clip((pred_final + 16.0) / 32.0, 0.0, 1.0)
        scaled_safe = np.clip((pred_safe + 16.0) / 32.0, 0.0, 1.0)
        sat_mask = (scaled <= 0.0) | (scaled >= 1.0)
        scaled[sat_mask] = scaled_safe[sat_mask]

        # convert back to raw-space final for OOF comparison (optional)
        # We'll store pred_final (raw) and also scaled_final
        oof_final[va] = pred_final
        oof_safe[va] = pred_safe
        oof_fancy[va] = pred_fancy
        oof_norm_ok[va] = norm_ok
        oof_absdiff[va] = abs_df
        oof_fallback[va] = fallback_mask.astype(float)
        oof_sat[va] = sat_mask.astype(float)

        mse = mean_squared_error(y[va], pred_final)
        print(f"[OOF v6] fold {fold} | n_va={len(va)} | mse(raw)={mse:.6f} | fallback={int(fallback_mask.sum())}")

    if np.isnan(oof_final).any():
        raise RuntimeError("OOF v6 predictions contain NaNs.")

    out = pd.DataFrame({
        "id": train_df["id"].values if "id" in train_df.columns else np.arange(len(train_df)),
        "participant_id": train_df["participant_id"].astype(int).values,
        "y_true": y.astype(float),
        "pred_oof": oof_final.astype(float),
        "pred_safe_oof": oof_safe.astype(float),
        "pred_fancy_oof": oof_fancy.astype(float),
        "norm_ok": oof_norm_ok.astype(float),
        "abs_diff_safe_fancy": oof_absdiff.astype(float),
        "fallback_used": oof_fallback.astype(float),
        "sat_replaced": oof_sat.astype(float),
    })
    out["resid"] = out["y_true"] - out["pred_oof"]

    out["scaled_pred_oof"] = np.clip((out["pred_oof"].values + 16.0) / 32.0, 0.0, 1.0)
    out["scaled_y_true"] = np.clip((out["y_true"].values + 16.0) / 32.0, 0.0, 1.0)
    out["scaled_resid"] = out["scaled_y_true"] - out["scaled_pred_oof"]

    out_path = OOF_DIR / "left_right_v6__oof.csv"
    out.to_csv(out_path, index=False)

    mse_all = float(mean_squared_error(out["y_true"].values, out["pred_oof"].values))
    print(f"[OOF v6] saved: {out_path}")
    print(f"[OOF v6] overall mse(raw): {mse_all:.6f}")


# -----------------------------
# Main
# -----------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["train", "oof"],
        default="train",
        help="train = normal submission, oof = write OOF preds+residuals (no submission)",
    )
    args = parser.parse_args()

    train = pd.read_csv(DATA_PATH)
    test = pd.read_csv(TEST_PATH)

    dom_df = pd.read_csv(DOM_HAND_PATH)
    dom_map = dict(zip(dom_df.participant_id.astype(int), dom_df.dominant_hand))

    y = train["left_right"].values.astype(float)
    pids = train["participant_id"].values.astype(int)

    print("Extracting SAFE features.")
    X_safe = extract_features_safe(train, dom_map)
    print("SAFE feature count:", X_safe.drop(columns=["__pid__"]).shape[1])

    print("Extracting FANCY features.")
    X_fancy = extract_features_fancy(train, dom_map)
    print("FANCY feature count:", X_fancy.drop(columns=["__pid__"]).shape[1])

    print("\nTuning SAFE model.")
    alpha_s, hgb_s, df_s = tune_model(X_safe, y, pids, label="SAFE")

    print("\nTuning FANCY model.")
    alpha_f, hgb_f, df_f = tune_model(X_fancy, y, pids, label="FANCY")

    print("\nTop SAFE configs:")
    print(df_s.head(5)[["ridge_alpha", "hgb_params", "groupkfold_mse_mean", "kfold_mse_mean"]])

    print("\nTop FANCY configs:")
    print(df_f.head(5)[["ridge_alpha", "hgb_params", "groupkfold_mse_mean", "kfold_mse_mean"]])

    print("\nLearning disagreement threshold (OOF).")
    thr, abs_diff, _oof_safe_tmp, _oof_fancy_tmp = learn_disagreement_threshold(
        X_safe, X_fancy, y, pids, alpha_s, hgb_s, alpha_f, hgb_f
    )
    print("Disagreement threshold (99th pct) =", thr)

    # ---- OOF mode ----
    if args.mode == "oof":
        run_oof_v6(train, X_safe, X_fancy, y, pids, alpha_s, hgb_s, alpha_f, hgb_f, thr)
        return

    # fit final models
    ridge_s, hgb_s_fit, means_s, gm_s = fit_final_models(X_safe, y, pids, alpha_s, hgb_s)
    ridge_f, hgb_f_fit, means_f, gm_f = fit_final_models(X_fancy, y, pids, alpha_f, hgb_f)

    # predict on test
    print("\nExtracting SAFE test features.")
    Xt_safe = extract_features_safe(test, dom_map)
    test_pids = test["participant_id"].values.astype(int)
    pred_safe = predict_with_resid_models(Xt_safe, ridge_s, hgb_s_fit, means_s, gm_s, test_pids)

    print("Extracting FANCY test features.")
    Xt_fancy = extract_features_fancy(test, dom_map)
    pred_fancy = predict_with_resid_models(Xt_fancy, ridge_f, hgb_f_fit, means_f, gm_f, test_pids)

    norm_ok = Xt_fancy.get("norm_ok", pd.Series(np.ones(len(test), dtype=float))).values.astype(float)
    abs_df = np.abs(pred_fancy - pred_safe)
    use_fancy = (norm_ok > 0.5) & (abs_df <= thr)

    pred_final = pred_fancy.copy()
    fallback_mask = ~use_fancy
    pred_final[fallback_mask] = (
        W_SAFE_FALLBACK * pred_safe[fallback_mask] + (1.0 - W_SAFE_FALLBACK) * pred_fancy[fallback_mask]
    )

    scaled = np.clip((pred_final + 16.0) / 32.0, 0.0, 1.0)
    scaled_safe = np.clip((pred_safe + 16.0) / 32.0, 0.0, 1.0)
    sat_mask = (scaled <= 0.0) | (scaled >= 1.0)
    scaled[sat_mask] = scaled_safe[sat_mask]

    sub = pd.DataFrame({
        "id": test["id"],
        "scaled_angle": 0.5,
        "scaled_depth": 0.5,
        "scaled_left_right": scaled,
    })

    out_path = SUB_DIR / "baseline_left_right_v6.csv"
    sub.to_csv(out_path, index=False)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
