# src/baseline_angle_v7_lowrisk.py
"""
ANGLE v7 (LOW-RISK upgrade)

Keeps v6 feature set + Ridge/HGB blend + leakage-safe participant-mean residual correction.

Low-risk upgrades vs v6:
1) Release proxy improved: peak 3D wrist speed (normalized + rotated coords)
2) Residual shrinkage (tuned): pred = mean_pid + shrink * pred_resid
   - shrink < 1 often reduces overfit/noise and improves leaderboard MSE
3) Slightly denser blend weight grid (still small search)

Outputs:
- submissions/inputs/angle/baseline_angle_v7.csv

NEW (for EDA):
- Run with --oof to save OOF predictions on TRAIN to:
  oof/angle_v7_oof.csv  (columns: id,pred)
"""

import ast
import time
import argparse
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold, KFold
from sklearn.metrics import mean_squared_error

# ----------------------------
# Paths (relative + robust)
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

DATA = ROOT / "data"
OUT = ROOT / "outputs"          
OOF_DIR = ROOT / "oof"          

# keep v6 model outputs from cluttering:
SUB_DIR = ROOT / "submissions" / "inputs"

OUT.mkdir(parents=True, exist_ok=True)
OOF_DIR.mkdir(parents=True, exist_ok=True)
SUB_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_PATH = DATA / "train.csv"
TEST_PATH = DATA / "test.csv"
SUB_TEMPLATE_PATH = DATA / "submission.csv"

# dominant hand file 
DOM_HAND_PATH = ROOT / "src" / "utils" / "dominant_hand_by_participant.csv"


# ----------------------------
# Constants / knobs
# ----------------------------
ANGLE_MIN, ANGLE_MAX = 30.0, 60.0
RANDOM_STATE = 42

N_RESAMPLE = 60
LATE_FRAC = 0.25

# release window around proxy index
REL_PRE = 6
REL_POST = 6

# xcorr settings
MAX_LAG = 10
EPS = 1e-6

# Search grids (still small)
RIDGE_GRID = [0.3, 1.0, 3.0, 10.0, 30.0]
W_RIDGE_GRID = [0.15, 0.2, 0.35, 0.5, 0.65]  # weight on Ridge (rest is HGB)

# NEW: shrink residual amplitude around participant mean
SHRINK_GRID = [0.85, 0.90, 0.95, 1.00]

HGB_GRID = [
    {"max_depth": 3, "learning_rate": 0.06, "max_iter": 350, "min_samples_leaf": 20, "l2_regularization": 0.0},
    {"max_depth": 4, "learning_rate": 0.06, "max_iter": 350, "min_samples_leaf": 25, "l2_regularization": 0.0},
    {"max_depth": 4, "learning_rate": 0.05, "max_iter": 450, "min_samples_leaf": 30, "l2_regularization": 0.1},
]

# ----------------------------
# CLI
# ----------------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--oof", action="store_true", help="Generate OOF preds on TRAIN and exit")
    p.add_argument("--folds", type=int, default=5, help="GroupKFold folds")
    p.add_argument("--out_oof", type=str, default=None, help="Path to save OOF CSV (id,pred)")
    return p.parse_args()

# ----------------------------
# Helpers
# ----------------------------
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
    t_old = np.linspace(0.0, 1.0, len(x))
    t_new = np.linspace(0.0, 1.0, n)
    return np.interp(t_new, t_old, x).astype(float)

def rotate_xy(x, y, theta):
    ct, st = np.cos(theta), np.sin(theta)
    return ct * x - st * y, st * x + ct * y

def clip01(x):
    return np.clip(x, 0.0, 1.0)

def scale_angle(a):
    return (a - ANGLE_MIN) / (ANGLE_MAX - ANGLE_MIN)

def median_impute_df(X):
    X = X.copy()
    for c in X.columns:
        if X[c].isna().any():
            X[c] = X[c].fillna(X[c].median())
    return X

def _late(x):
    k0 = int((1.0 - LATE_FRAC) * len(x))
    return x[k0:]

def seq_features(x, prefix):
    keys = [
        "mean","std","min","max","range","t_peak",
        "vel_mean","vel_std","vel_max",
        "acc_mean","acc_max",
        "late_mean","late_std","late_min","late_max","late_range",
        "late_vel_mean","late_vel_max",
        "late_slope",
    ]
    if x is None or len(x) < 10:
        return {f"{prefix}_{k}": np.nan for k in keys}

    feats = {}
    feats[f"{prefix}_mean"] = float(np.mean(x))
    feats[f"{prefix}_std"] = float(np.std(x))
    feats[f"{prefix}_min"] = float(np.min(x))
    feats[f"{prefix}_max"] = float(np.max(x))
    feats[f"{prefix}_range"] = float(np.max(x) - np.min(x))
    feats[f"{prefix}_t_peak"] = float(np.argmax(x) / (len(x) - 1))

    dx = np.diff(x)
    adx = np.abs(dx)
    feats[f"{prefix}_vel_mean"] = float(np.mean(adx))
    feats[f"{prefix}_vel_std"] = float(np.std(adx))
    feats[f"{prefix}_vel_max"] = float(np.max(adx))

    ddx = np.diff(dx)
    addx = np.abs(ddx)
    feats[f"{prefix}_acc_mean"] = float(np.mean(addx)) if addx.size else 0.0
    feats[f"{prefix}_acc_max"]  = float(np.max(addx)) if addx.size else 0.0

    late = _late(x)
    feats[f"{prefix}_late_mean"] = float(np.mean(late))
    feats[f"{prefix}_late_std"] = float(np.std(late))
    feats[f"{prefix}_late_min"] = float(np.min(late))
    feats[f"{prefix}_late_max"] = float(np.max(late))
    feats[f"{prefix}_late_range"] = float(np.max(late) - np.min(late))

    dlate = np.diff(late)
    adlate = np.abs(dlate)
    feats[f"{prefix}_late_vel_mean"] = float(np.mean(adlate)) if adlate.size else 0.0
    feats[f"{prefix}_late_vel_max"]  = float(np.max(adlate)) if adlate.size else 0.0

    if len(late) >= 4:
        tt = np.linspace(0, 1, len(late))
        feats[f"{prefix}_late_slope"] = float(np.polyfit(tt, late, 1)[0])
    else:
        feats[f"{prefix}_late_slope"] = 0.0

    return feats

def window_features(x, t0, prefix):
    keys = ["w_mean","w_std","w_min","w_max","w_range","w_slope","w_vel_mean"]
    if x is None or len(x) != N_RESAMPLE or not np.isfinite(t0):
        return {f"{prefix}_{k}": np.nan for k in keys}

    i0 = int(np.clip(int(t0), 0, N_RESAMPLE - 1))
    lo = max(0, i0 - REL_PRE)
    hi = min(N_RESAMPLE, i0 + REL_POST + 1)
    w = x[lo:hi]
    if len(w) < 6:
        return {f"{prefix}_{k}": np.nan for k in keys}

    feats = {}
    feats[f"{prefix}_w_mean"] = float(np.mean(w))
    feats[f"{prefix}_w_std"] = float(np.std(w))
    feats[f"{prefix}_w_min"] = float(np.min(w))
    feats[f"{prefix}_w_max"] = float(np.max(w))
    feats[f"{prefix}_w_range"] = float(np.max(w) - np.min(w))

    tt = np.linspace(0, 1, len(w))
    feats[f"{prefix}_w_slope"] = float(np.polyfit(tt, w, 1)[0])

    dw = np.diff(w)
    feats[f"{prefix}_w_vel_mean"] = float(np.mean(np.abs(dw))) if dw.size else 0.0
    return feats

def xcorr_feats(a, b, prefix, max_lag=MAX_LAG):
    keys = ["maxcorr", "lag_maxcorr"]
    if a is None or b is None or len(a) != N_RESAMPLE or len(b) != N_RESAMPLE:
        return {f"{prefix}_{k}": np.nan for k in keys}

    aa = a - np.mean(a)
    bb = b - np.mean(b)
    na = np.linalg.norm(aa)
    nb = np.linalg.norm(bb)
    if na < 1e-9 or nb < 1e-9:
        return {f"{prefix}_maxcorr": 0.0, f"{prefix}_lag_maxcorr": 0.0}

    aa = aa / na
    bb = bb / nb

    lags = np.arange(-max_lag, max_lag + 1)
    corrs = []
    for lag in lags:
        if lag < 0:
            corrs.append(float(np.dot(aa[:lag], bb[-lag:])))
        elif lag > 0:
            corrs.append(float(np.dot(aa[lag:], bb[:-lag])))
        else:
            corrs.append(float(np.dot(aa, bb)))

    corrs = np.array(corrs)
    idx = int(np.argmax(corrs))
    lag = int(lags[idx])
    return {
        f"{prefix}_maxcorr": float(corrs[idx]),
        f"{prefix}_lag_maxcorr": float(lag / max(1, max_lag)),
    }

# ----------------------------
# Feature extraction
# ----------------------------
BASE_JOINTS = [
    "left_knee","right_knee",
    "left_hip","right_hip","mid_hip",
    "left_shoulder","right_shoulder",
    "neck","nose",
]

def build_feature_row(row, dominant_hand):
    feats = {}

    # anchor (mid_hip) for centering
    ax = resample_1d(parse_list(row.get("mid_hip_x")))
    ay = resample_1d(parse_list(row.get("mid_hip_y")))
    az = resample_1d(parse_list(row.get("mid_hip_z")))
    if len(ax) != N_RESAMPLE:
        ax = np.zeros(N_RESAMPLE); ay = np.zeros(N_RESAMPLE); az = np.zeros(N_RESAMPLE)

    # shoulders for scaling + rotation
    lsx = resample_1d(parse_list(row.get("left_shoulder_x")))
    lsy = resample_1d(parse_list(row.get("left_shoulder_y")))
    rsx = resample_1d(parse_list(row.get("right_shoulder_x")))
    rsy = resample_1d(parse_list(row.get("right_shoulder_y")))

    shoulder_width = 1.0
    theta = 0.0
    if len(lsx) == N_RESAMPLE and len(rsx) == N_RESAMPLE:
        d = np.sqrt((rsx - lsx)**2 + (rsy - lsy)**2)
        shoulder_width = float(np.median(d)) if np.isfinite(np.median(d)) else 1.0
        shoulder_width = max(shoulder_width, EPS)

        vx = float(np.mean((rsx - lsx) / shoulder_width))
        vy = float(np.mean((rsy - lsy) / shoulder_width))
        theta = -float(np.arctan2(vy, vx))

    feats["shot_scale_shoulder_width"] = float(shoulder_width)
    feats["shot_theta"] = float(theta)

    # base posture z normalized
    for j in BASE_JOINTS:
        z = resample_1d(parse_list(row.get(f"{j}_z")))
        if len(z) == N_RESAMPLE:
            z = (z - az) / shoulder_width
        feats.update(seq_features(z, prefix=f"{j}_zN"))

    shoot = "right" if dominant_hand == "right" else "left"

    chain = {}
    for part in ["wrist","elbow","shoulder"]:
        x = resample_1d(parse_list(row.get(f"{shoot}_{part}_x")))
        y = resample_1d(parse_list(row.get(f"{shoot}_{part}_y")))
        z = resample_1d(parse_list(row.get(f"{shoot}_{part}_z")))

        if len(x) == N_RESAMPLE:
            x = (x - ax) / shoulder_width
            y = (y - ay) / shoulder_width
            z = (z - az) / shoulder_width
            xR, yR = rotate_xy(x, y, theta)
        else:
            xR = np.array([], dtype=float)
            yR = np.array([], dtype=float)
            z  = np.array([], dtype=float)

        chain[(part, "xR")] = xR
        chain[(part, "yR")] = yR
        chain[(part, "z")]  = z

        feats.update(seq_features(xR, prefix=f"shoot_{part}_xR"))
        feats.update(seq_features(yR, prefix=f"shoot_{part}_yR"))
        feats.update(seq_features(z,  prefix=f"shoot_{part}_zN"))

    def rel(a,b,axname):
        A = chain.get((a, axname), np.array([], dtype=float))
        B = chain.get((b, axname), np.array([], dtype=float))
        if len(A) == N_RESAMPLE and len(B) == N_RESAMPLE:
            return A - B
        return np.array([], dtype=float)

    for axname in ["xR","yR","z"]:
        feats.update(seq_features(rel("wrist","elbow",axname), prefix=f"rel_we_{axname}"))
        feats.update(seq_features(rel("elbow","shoulder",axname), prefix=f"rel_es_{axname}"))
        feats.update(seq_features(rel("wrist","shoulder",axname), prefix=f"rel_ws_{axname}"))

    wx, wy, wz = chain.get(("wrist","xR"), np.array([])), chain.get(("wrist","yR"), np.array([])), chain.get(("wrist","z"), np.array([]))
    ex, ey, ez = chain.get(("elbow","xR"), np.array([])), chain.get(("elbow","yR"), np.array([])), chain.get(("elbow","z"), np.array([]))
    sx, sy, sz = chain.get(("shoulder","xR"), np.array([])), chain.get(("shoulder","yR"), np.array([])), chain.get(("shoulder","z"), np.array([]))

    if len(wx) == N_RESAMPLE and len(ex) == N_RESAMPLE:
        we_mag = np.sqrt((wx-ex)**2 + (wy-ey)**2 + (wz-ez)**2)
        feats.update(seq_features(we_mag, prefix="rel_we_mag"))
    else:
        feats.update(seq_features(np.array([], dtype=float), prefix="rel_we_mag"))

    if len(ex) == N_RESAMPLE and len(sx) == N_RESAMPLE:
        es_mag = np.sqrt((ex-sx)**2 + (ey-sy)**2 + (ez-sz)**2)
        feats.update(seq_features(es_mag, prefix="rel_es_mag"))
    else:
        feats.update(seq_features(np.array([], dtype=float), prefix="rel_es_mag"))

    # Release proxy: peak 3D wrist speed (normalized coords)
    t_rel = np.nan
    if len(wx) == N_RESAMPLE and len(wy) == N_RESAMPLE and len(wz) == N_RESAMPLE:
        vx = np.diff(wx); vy = np.diff(wy); vz = np.diff(wz)
        sp = np.sqrt(vx*vx + vy*vy + vz*vz)
        t_rel = float(np.argmax(sp) + 1) if sp.size else np.nan

    feats.update(window_features(chain.get(("wrist","xR"), np.array([], dtype=float)), t_rel, prefix="relwin_wrist_xR"))
    feats.update(window_features(chain.get(("wrist","yR"), np.array([], dtype=float)), t_rel, prefix="relwin_wrist_yR"))
    feats.update(window_features(chain.get(("wrist","z"),  np.array([], dtype=float)), t_rel, prefix="relwin_wrist_zN"))
    feats.update(window_features(chain.get(("elbow","z"),  np.array([], dtype=float)), t_rel, prefix="relwin_elbow_zN"))
    feats.update(window_features(chain.get(("shoulder","z"), np.array([], dtype=float)), t_rel, prefix="relwin_shoulder_zN"))

    if len(wz) == N_RESAMPLE and len(ez) == N_RESAMPLE:
        tw = np.argmax(wz) / (N_RESAMPLE - 1)
        te = np.argmax(ez) / (N_RESAMPLE - 1)
        feats["lag_tpeak_wrist_minus_elbow_z"] = float(tw - te)
    else:
        feats["lag_tpeak_wrist_minus_elbow_z"] = np.nan

    feats.update(xcorr_feats(wz, ez, prefix="xcorr_wrist_elbow_z"))
    feats.update(xcorr_feats(wx, ex, prefix="xcorr_wrist_elbow_xR"))

    return feats

def make_feature_table(df, dom_map):
    rows = []
    for _, r in df.iterrows():
        pid = int(r["participant_id"])
        dom = dom_map.get(pid, "right")
        rows.append(build_feature_row(r, dom))
    return median_impute_df(pd.DataFrame(rows))

# ----------------------------
# CV + train
# ----------------------------
def fit_predict_blend(X_tr, y_tr_resid, X_va, ridge_alpha, hgb_params, w_ridge):
    ridge = Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=ridge_alpha, random_state=RANDOM_STATE))
    ])
    ridge.fit(X_tr, y_tr_resid)
    pr = ridge.predict(X_va)

    hgb = HistGradientBoostingRegressor(random_state=RANDOM_STATE, **hgb_params)
    hgb.fit(X_tr, y_tr_resid)
    ph = hgb.predict(X_va)

    return w_ridge * pr + (1.0 - w_ridge) * ph

def cv_search(X, y, pids):
    kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    gkf = GroupKFold(n_splits=min(5, len(np.unique(pids))))

    results = []
    for alpha in RIDGE_GRID:
        for w in W_RIDGE_GRID:
            for shrink in SHRINK_GRID:
                for hgb_params in HGB_GRID:
                    k_mses, g_mses = [], []

                    for tr, va in kf.split(X):
                        means = pd.Series(y[tr]).groupby(pids[tr]).mean()
                        gm = float(np.mean(y[tr]))
                        y_tr_resid = y[tr] - np.array([float(means.get(pid, gm)) for pid in pids[tr]])

                        pred_resid = fit_predict_blend(
                            X.iloc[tr], y_tr_resid, X.iloc[va],
                            ridge_alpha=alpha, hgb_params=hgb_params, w_ridge=w
                        )
                        mean_va = np.array([float(means.get(pid, gm)) for pid in pids[va]])
                        pred = mean_va + float(shrink) * pred_resid
                        pred = np.clip(pred, ANGLE_MIN, ANGLE_MAX)
                        k_mses.append(mean_squared_error(y[va], pred))

                    for tr, va in gkf.split(X, y, groups=pids):
                        means = pd.Series(y[tr]).groupby(pids[tr]).mean()
                        gm = float(np.mean(y[tr]))
                        y_tr_resid = y[tr] - np.array([float(means.get(pid, gm)) for pid in pids[tr]])

                        pred_resid = fit_predict_blend(
                            X.iloc[tr], y_tr_resid, X.iloc[va],
                            ridge_alpha=alpha, hgb_params=hgb_params, w_ridge=w
                        )
                        mean_va = np.array([float(means.get(pid, gm)) for pid in pids[va]])
                        pred = mean_va + float(shrink) * pred_resid
                        pred = np.clip(pred, ANGLE_MIN, ANGLE_MAX)
                        g_mses.append(mean_squared_error(y[va], pred))

                    results.append({
                        "ridge_alpha": float(alpha),
                        "w_ridge": float(w),
                        "shrink": float(shrink),
                        "hgb_params": str(hgb_params),
                        "kfold_mse_mean": float(np.mean(k_mses)),
                        "groupkfold_mse_mean": float(np.mean(g_mses)),
                    })

    return pd.DataFrame(results).sort_values("groupkfold_mse_mean")

def make_oof_predictions_v7(train, X_train, y, pids, best_alpha, best_w, best_shrink, best_hgb, folds):
    """
    Leakage-safe OOF:
    - per fold, participant means computed on tr only
    - model trained on tr residuals
    - pred = mean_va(tr-only) + shrink * pred_resid
    """
    ids = train["id"].values
    oof = np.zeros(len(y), dtype=float)

    gkf = GroupKFold(n_splits=min(folds, len(np.unique(pids))))
    for fold, (tr, va) in enumerate(gkf.split(X_train, y, groups=pids), start=1):
        means = pd.Series(y[tr]).groupby(pids[tr]).mean()
        gm = float(np.mean(y[tr]))
        y_tr_resid = y[tr] - np.array([float(means.get(pid, gm)) for pid in pids[tr]])

        pred_resid = fit_predict_blend(
            X_train.iloc[tr], y_tr_resid, X_train.iloc[va],
            ridge_alpha=best_alpha, hgb_params=best_hgb, w_ridge=best_w
        )
        mean_va = np.array([float(means.get(pid, gm)) for pid in pids[va]])
        pred = mean_va + float(best_shrink) * pred_resid
        pred = np.clip(pred, ANGLE_MIN, ANGLE_MAX)

        oof[va] = pred
        print(f"[OOF] fold {fold} done")

    return pd.DataFrame({"id": ids, "pred": oof})

# ----------------------------
# Main
# ----------------------------
def main():
    args = parse_args()
    t0 = time.time()

    # ----------------------------
    # Load data
    # ----------------------------
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    sub = pd.read_csv(SUB_TEMPLATE_PATH)

    # ----------------------------
    # Load dominant hand mapping (robust column detection)
    # ----------------------------
    dom_df = pd.read_csv(DOM_HAND_PATH)

    pid_col = None
    hand_col = None
    for c in dom_df.columns:
        cl = c.strip().lower()
        if pid_col is None and ("participant" in cl or cl.startswith("particip")):
            pid_col = c
        if hand_col is None and ("dominant" in cl):
            hand_col = c

    if pid_col is None or hand_col is None:
        raise ValueError(
            f"Could not detect participant/dominant columns in {DOM_HAND_PATH}. "
            f"Found columns: {list(dom_df.columns)}"
        )

    dom_map = dict(
        zip(
            dom_df[pid_col].astype(int),
            dom_df[hand_col].astype(str).str.lower()
        )
    )

    # ----------------------------
    # Build features
    # ----------------------------
    print("=== Building v7 feature tables (angle) ===")
    X_train = make_feature_table(train, dom_map)
    X_test = make_feature_table(test, dom_map).reindex(columns=X_train.columns)
    X_test = median_impute_df(X_test)

    y = train["angle"].astype(float).values
    pids = train["participant_id"].astype(int).values

    print(f"Feature count: {X_train.shape[1]}")
    print(f"Train rows: {X_train.shape[0]} | Test rows: {X_test.shape[0]}")
    print(f"y(angle) stats: mean={y.mean():.4f} std={y.std():.4f} min={y.min():.4f} max={y.max():.4f}")

    # ----------------------------
    # Hyperparameter search
    # ----------------------------
    cv_df = cv_search(X_train, y, pids)
    cv_path = OUT / "angle_v7_cv_results.csv"
    cv_df.to_csv(cv_path, index=False)

    best = cv_df.iloc[0]
    best_alpha = float(best["ridge_alpha"])
    best_w = float(best["w_ridge"])
    best_shrink = float(best["shrink"])
    best_hgb = ast.literal_eval(best["hgb_params"])

    print("\n=== Best config ===")
    print("best_alpha =", best_alpha)
    print("best_w_ridge =", best_w)
    print("best_shrink =", best_shrink)
    print("best_hgb_params =", best_hgb)
    print("CV saved to:", cv_path)

    # ======================================================
    # OOF MODE
    # ======================================================
    if args.oof:
        out_oof = args.out_oof or str(OOF_DIR / "angle_v7_oof.csv")

        oof_df = make_oof_predictions_v7(
            train=train,
            X_train=X_train,
            y=y,
            pids=pids,
            best_alpha=best_alpha,
            best_w=best_w,
            best_shrink=best_shrink,
            best_hgb=best_hgb,
            folds=args.folds,
        )

        Path(out_oof).parent.mkdir(parents=True, exist_ok=True)
        oof_df.to_csv(out_oof, index=False)

        print(f"[OOF] saved -> {out_oof}")
        print(f"Runtime: {time.time() - t0:.1f}s")
        return

    # ======================================================
    # NORMAL SUBMISSION MODE
    # ======================================================
    means = pd.Series(y).groupby(pids).mean()
    gm = float(np.mean(y))
    y_resid = y - np.array([float(means.get(pid, gm)) for pid in pids])

    ridge_final = Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=best_alpha, random_state=RANDOM_STATE))
    ])
    ridge_final.fit(X_train, y_resid)

    hgb_final = HistGradientBoostingRegressor(
        random_state=RANDOM_STATE,
        **best_hgb
    )
    hgb_final.fit(X_train, y_resid)

    test_pids = test["participant_id"].astype(int).values
    test_mean = np.array([float(means.get(pid, gm)) for pid in test_pids])

    pred_r = ridge_final.predict(X_test)
    pred_h = hgb_final.predict(X_test)
    pred_resid = best_w * pred_r + (1.0 - best_w) * pred_h

    angle_pred = test_mean + best_shrink * pred_resid
    angle_pred = np.clip(angle_pred, ANGLE_MIN, ANGLE_MAX)

    sub["scaled_angle"] = clip01(scale_angle(angle_pred))

    out_path = SUB_DIR / "baseline_angle_v7.csv"
    sub.to_csv(out_path, index=False)

    print("\nSaved submission:", out_path)
    print(f"Runtime: {time.time() - t0:.1f}s")
