# src/baseline_depth_v12.py
"""
DEPTH v12 (DIVERSITY INJECTION) — Frequency-domain (DCT) + phase/lag features + SVR (RBF)

Goal:
- Be meaningfully less correlated with your HGB/ET family (v5/v6/v9b/v10),
  by changing BOTH:
  (1) representation: signal/DCT coefficients instead of summary stats
  (2) model class: kernel SVR instead of trees/boosting

Key ideas:
A) Same shot-centered normalization (mid_hip, shoulder width, rotate XY)
B) For dominant wrist/elbow/shoulder, compute:
   - DCT coeffs of xR,yR,z (first K)
   - derivative DCT coeffs (shape of velocity)
   - low/high frequency energy ratio
C) Timing relationship features:
   - lag (argmax cross-correlation) between wrist_z and elbow_z
   - lag between wrist_z and shoulder_z
D) Model:
   - Optional PID standardization of target (like your v10robust)
   - SVR with RBF kernel (C, gamma tuned lightly)
E) OOF uses GroupKFold

Outputs:
- outputs/oof/depth_v12_freqsvr__oof.csv
- submissions/inputs/depth/baseline_depth_v12_freqsvr.csv

Run:
  python src/baseline_depth_v12_freqsvr.py --mode train
  python src/baseline_depth_v12_freqsvr.py --mode oof
"""

from __future__ import annotations
import ast
import time
import argparse
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

# ----------------------------
# Paths / constants (relative + robust)
# ----------------------------
from pathlib import Path

def find_repo_root(start: Path) -> Path:
    p = start.resolve()
    for _ in range(10):
        if (p / "data").exists():
            return p
        p = p.parent
    raise RuntimeError("Could not locate repo root (no 'data' folder found).")

ROOT = find_repo_root(Path(__file__))

DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"

# keep model outputs clean (no clutter)
SUB_DIR = ROOT / "submissions" / "inputs"

OUT_DIR.mkdir(parents=True, exist_ok=True)
SUB_DIR.mkdir(parents=True, exist_ok=True)

OOF_DIR = OUT_DIR / "oof"
OOF_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_PATH = DATA_DIR / "train.csv"
TEST_PATH = DATA_DIR / "test.csv"
SUB_TEMPLATE_PATH = DATA_DIR / "submission.csv"

# dominant hand file (final location)
DOM_HAND_PATH = ROOT / "src" / "utils" / "dominant_hand_by_participant.csv"

DEPTH_MIN = -12.0
DEPTH_MAX = 30.0

RANDOM_STATE = 42
N_RESAMPLE = 60
EPS = 1e-6

# DCT settings
K_DCT = 10          # number of low-frequency coeffs to keep per signal
MAX_LAG = 8         # for cross-correlation lag features (frames)

# Target standardization per participant (like v10robust)
USE_PID_Z = True

def scale_minmax(x, x_min, x_max):
    return (x - x_min) / (x_max - x_min)

def clip01(x):
    return np.clip(x, 0.0, 1.0)

def parse_list(cell):
    if cell is None or (isinstance(cell, float) and np.isnan(cell)):
        return np.array([], dtype=float)
    s = str(cell).strip().replace("NaN", "None").replace("nan", "None")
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

def resample_1d(x, n=N_RESAMPLE):
    if x is None or len(x) < 2:
        return np.array([], dtype=float)
    t_old = np.linspace(0, 1, len(x))
    t_new = np.linspace(0, 1, n)
    return np.interp(t_new, t_old, x).astype(float)

def rotate_xy(x, y, theta):
    ct, st = np.cos(theta), np.sin(theta)
    return ct * x - st * y, st * x + ct * y

def median_impute_df(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    for c in X.columns:
        if X[c].isna().any():
            X[c] = X[c].fillna(X[c].median())
    return X

# ---- simple DCT (type-II) without scipy ----
def dct_type2(x: np.ndarray) -> np.ndarray:
    """
    DCT-II, unnormalized. Good enough for relative coefficients.
    """
    x = np.asarray(x, dtype=float)
    N = x.size
    if N == 0:
        return np.zeros(0, dtype=float)
    n = np.arange(N)
    k = np.arange(N)[:, None]
    # cos(pi/N * (n + 0.5) * k)
    M = np.cos((np.pi / N) * (n + 0.5) * k)
    return M @ x

def energy_ratio(coeffs: np.ndarray, split_k: int = 6) -> float:
    """
    Ratio of low-frequency energy to total energy.
    """
    if coeffs.size == 0:
        return np.nan
    e = coeffs**2
    lo = np.sum(e[:min(split_k, len(e))])
    tot = np.sum(e) + EPS
    return float(lo / tot)

def xcorr_lag(a: np.ndarray, b: np.ndarray, max_lag: int = MAX_LAG) -> float:
    """
    Return lag in [-max_lag, +max_lag] that maximizes correlation
    (positive lag => a leads b).
    """
    if a.size != b.size or a.size < 10:
        return np.nan
    a0 = a - np.mean(a)
    b0 = b - np.mean(b)
    best_lag = 0
    best_val = -1e18
    for lag in range(-max_lag, max_lag + 1):
        if lag < 0:
            x = a0[-lag:]
            y = b0[:len(x)]
        elif lag > 0:
            x = a0[:-lag]
            y = b0[lag:]
        else:
            x = a0
            y = b0
        denom = (np.linalg.norm(x) * np.linalg.norm(y) + EPS)
        val = float(np.dot(x, y) / denom)
        if val > best_val:
            best_val = val
            best_lag = lag
    return float(best_lag)

RELEASE_PARTS = ["wrist", "elbow", "shoulder"]

def compute_pid_mean_std(y, pids, eps=1e-6):
    s = pd.Series(y)
    means = s.groupby(pids).mean().to_dict()
    stds  = s.groupby(pids).std().to_dict()

    glob_mean = float(np.mean(y))
    glob_std  = float(np.std(y))
    if not np.isfinite(glob_std) or glob_std < eps:
        glob_std = 1.0

    means = {int(k): float(v) for k, v in means.items()}
    stds  = {int(k): float(max(v if np.isfinite(v) else 0.0, eps)) for k, v in stds.items()}
    return means, stds, glob_mean, glob_std

def pid_mean_arr(pids, means, glob_mean):
    return np.array([means.get(int(pid), glob_mean) for pid in pids], dtype=float)

def pid_std_arr(pids, stds, glob_std):
    return np.array([stds.get(int(pid), glob_std) for pid in pids], dtype=float)

def make_feature_table(df: pd.DataFrame, dom_map: dict) -> pd.DataFrame:
    rows = []

    for _, r in df.iterrows():
        pid = int(r["participant_id"])
        dom_hand = dom_map.get(pid, "right")
        D = "right" if dom_hand == "right" else "left"

        feats = {"participant_id": pid}

        # anchor = mid_hip
        ax = resample_1d(parse_list(r.get("mid_hip_x")))
        ay = resample_1d(parse_list(r.get("mid_hip_y")))
        az = resample_1d(parse_list(r.get("mid_hip_z")))
        if len(ax) != N_RESAMPLE:
            ax = np.zeros(N_RESAMPLE); ay = np.zeros(N_RESAMPLE); az = np.zeros(N_RESAMPLE)

        # shoulders for scale + rotation
        lsx = resample_1d(parse_list(r.get("left_shoulder_x")))
        lsy = resample_1d(parse_list(r.get("left_shoulder_y")))
        rsx = resample_1d(parse_list(r.get("right_shoulder_x")))
        rsy = resample_1d(parse_list(r.get("right_shoulder_y")))

        shoulder_width = 1.0
        theta = 0.0
        if (len(lsx) == N_RESAMPLE and len(lsy) == N_RESAMPLE and len(rsx) == N_RESAMPLE and len(rsy) == N_RESAMPLE):
            d = np.sqrt((rsx - lsx)**2 + (rsy - lsy)**2)
            shoulder_width = float(np.median(d)) if np.isfinite(np.median(d)) else 1.0
            shoulder_width = max(shoulder_width, EPS)

            vx = float(np.mean((rsx - lsx) / shoulder_width))
            vy = float(np.mean((rsy - lsy) / shoulder_width))
            theta = -float(np.arctan2(vy, vx))

        feats["shot_scale_shoulder_width"] = float(shoulder_width)
        feats["shot_theta"] = float(theta)

        chain = {}
        for part in RELEASE_PARTS:
            j = f"{D}_{part}"
            x = resample_1d(parse_list(r.get(f"{j}_x")))
            y = resample_1d(parse_list(r.get(f"{j}_y")))
            z = resample_1d(parse_list(r.get(f"{j}_z")))

            if len(x) == N_RESAMPLE:
                x = (x - ax) / shoulder_width
                y = (y - ay) / shoulder_width
                z = (z - az) / shoulder_width
                xR, yR = rotate_xy(x, y, theta)
            else:
                xR = np.zeros(N_RESAMPLE); yR = np.zeros(N_RESAMPLE); z = np.zeros(N_RESAMPLE)

            chain[(part, "xR")] = xR
            chain[(part, "yR")] = yR
            chain[(part, "z")]  = z

            # DCT features on position
            for axname, sig in [("xR", xR), ("yR", yR), ("z", z)]:
                c = dct_type2(sig)
                for k in range(K_DCT):
                    feats[f"dct_{part}_{axname}_{k}"] = float(c[k]) if k < len(c) else 0.0
                feats[f"dct_{part}_{axname}_energy_lo"] = energy_ratio(c, split_k=6)

                # DCT features on velocity (diff)
                v = np.diff(sig, prepend=sig[0])
                cv = dct_type2(v)
                for k in range(K_DCT):
                    feats[f"dctv_{part}_{axname}_{k}"] = float(cv[k]) if k < len(cv) else 0.0
                feats[f"dctv_{part}_{axname}_energy_lo"] = energy_ratio(cv, split_k=6)

        # Timing / lag relationships (depth mostly z)
        wz = chain[("wrist","z")]
        ez = chain[("elbow","z")]
        sz = chain[("shoulder","z")]
        feats["lag_wrist_vs_elbow_z"] = xcorr_lag(wz, ez, MAX_LAG)
        feats["lag_wrist_vs_shoulder_z"] = xcorr_lag(wz, sz, MAX_LAG)

        # Simple arc descriptors in normalized space (but still “signal-based”)
        feats["wrist_z_arc"] = float(np.max(wz) - wz[0])
        feats["wrist_z_end_minus_start"] = float(wz[-1] - wz[0])
        feats["wrist_z_peak_time"] = float(np.argmax(wz) / (N_RESAMPLE - 1))

        rows.append(feats)

    X = pd.DataFrame(rows)
    pids = X["participant_id"].astype(int).values
    X = X.drop(columns=["participant_id"])
    X = median_impute_df(X)
    X.attrs["pids"] = pids
    return X

def run_oof(train_df, X, y, pids):
    gkf = GroupKFold(n_splits=min(5, len(np.unique(pids))))
    oof_pred = np.full(len(y), np.nan, dtype=float)

    for fold, (tr, va) in enumerate(gkf.split(X, y, groups=pids), start=1):
        if USE_PID_Z:
            means, stds, glob_mean, glob_std = compute_pid_mean_std(y[tr], pids[tr])
            base_tr = pid_mean_arr(pids[tr], means, glob_mean)
            sc_tr   = pid_std_arr(pids[tr], stds, glob_std)
            y_tr = (y[tr] - base_tr) / sc_tr
        else:
            y_tr = y[tr]

        model = Pipeline([
            ("scaler", StandardScaler()),
            ("svr", SVR(kernel="rbf", C=25.0, gamma="scale", epsilon=0.05))
        ])
        model.fit(X.iloc[tr], y_tr)

        pred = model.predict(X.iloc[va])
        if USE_PID_Z:
            base_va = pid_mean_arr(pids[va], means, glob_mean)
            sc_va   = pid_std_arr(pids[va], stds, glob_std)
            pred = base_va + sc_va * pred

        oof_pred[va] = pred
        mse = mean_squared_error(y[va], pred)
        print(f"[OOF] fold {fold} | n_va={len(va)} | mse={mse:.6f}")

    out = pd.DataFrame({
        "id": train_df["id"].values,
        "participant_id": pids.astype(int),
        "y_true": y.astype(float),
        "pred_oof": oof_pred.astype(float),
    })
    out["resid"] = out["y_true"] - out["pred_oof"]
    out_path = OOF_DIR / "depth_v12_freqsvr__oof.csv"
    out.to_csv(out_path, index=False)

    mse_all = float(mean_squared_error(out["y_true"].values, out["pred_oof"].values))
    print(f"[OOF] saved: {out_path}")
    print(f"[OOF] overall mse: {mse_all:.6f}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["train", "oof"], default="train")
    args = parser.parse_args()

    t0 = time.time()
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    sub = pd.read_csv(SUB_TEMPLATE_PATH)

    dom_df = pd.read_csv(DOM_HAND_PATH)
    dom_map = dict(zip(dom_df["participant_id"].astype(int),
                       dom_df["dominant_hand"]))

    print("=== Building feature tables (v12 freq+svr) ===")
    X_train = make_feature_table(train, dom_map)
    pids_train = X_train.attrs["pids"]
    y = train["depth"].values.astype(float)

    X_test = make_feature_table(test, dom_map)
    pids_test = X_test.attrs["pids"]

    X_test = X_test.reindex(columns=X_train.columns)
    X_test = median_impute_df(X_test)

    print(f"X_train: {X_train.shape} | X_test: {X_test.shape}")

    # -------- OOF MODE --------
    if args.mode == "oof":
        run_oof(train, X_train, y, pids_train)
        print(f"Runtime (oof): {time.time() - t0:.1f}s")
        return

    # -------- TRAIN MODE --------
    if USE_PID_Z:
        means, stds, glob_mean, glob_std = compute_pid_mean_std(y, pids_train)
        base_tr = pid_mean_arr(pids_train, means, glob_mean)
        sc_tr   = pid_std_arr(pids_train, stds, glob_std)
        y_tr = (y - base_tr) / sc_tr
    else:
        y_tr = y

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("svr", SVR(kernel="rbf", C=25.0, gamma="scale", epsilon=0.05))
    ])

    model.fit(X_train, y_tr)

    pred = model.predict(X_test)

    if USE_PID_Z:
        base_te = pid_mean_arr(pids_test, means, glob_mean)
        sc_te   = pid_std_arr(pids_test, stds, glob_std)
        pred = base_te + sc_te * pred

    scaled_depth = clip01(scale_minmax(pred, DEPTH_MIN, DEPTH_MAX))
    sub["scaled_depth"] = scaled_depth

    out_path = SUB_DIR / "baseline_depth_v12_freqsvr.csv"
    sub.to_csv(out_path, index=False)

    print("Saved submission ->", out_path)
    print(f"Runtime: {time.time() - t0:.1f}s")

if __name__ == "__main__":
    main()