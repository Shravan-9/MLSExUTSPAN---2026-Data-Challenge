"""
DEPTH v10 (ROBUST + PID STANDARDIZED RESIDUALS + RELEASE DYNAMICS + FINGER FEATURES)

Key idea (fixes PID 5 compression):
- Train target as z-score per participant:
    y_z = (y - mean_pid) / std_pid
  Predict y_z, then unscale:
    y_hat = mean_pid + std_pid * y_z_hat

This helps PID 5 because PID 5 has much larger variance than others, and mean-only residualization
still causes the model to "play safe" and predict near the mean.

Outputs:
- submissions/inputs/depth/baseline_depth_v10robust.csv
- OOF: outputs/oof/depth_v10__oof.csv (id, participant_id, y_true, pred_oof, resid)

Run:
  python src/baseline_depth_v10_robust_pid.py --mode train
  python src/baseline_depth_v10_robust_pid.py --mode oof
"""

import ast
import time
import argparse
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_squared_error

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
LATE_FRAC = 0.25
EPS = 1e-6
REL_PRE = 6
REL_POST = 6

# Outlier control on standardized residual predictions (z-space)
USE_Z_WINSORIZE = True
WINSOR_K = 3.0          # clip z-preds to +/-K
PID5_K_MULT = 2.0       # allow larger swings for pid=5 (avoid killing extremes)

VERBOSE = True

# ----------------------------
# Helpers
# ----------------------------
def log(msg):
    if VERBOSE:
        print(str(msg), flush=True)  # keep ASCII-safe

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

def _late(x):
    k0 = int((1.0 - LATE_FRAC) * len(x))
    return x[k0:]

def median_impute_df(X):
    X = X.copy()
    for c in X.columns:
        if X[c].isna().any():
            X[c] = X[c].fillna(X[c].median())
    return X

def seq_features(x, prefix):
    keys = [
        "mean","std","min","max","range","t_peak",
        "vel_mean","vel_std","vel_max",
        "acc_mean","acc_max",
        "smoothness",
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

    feats[f"{prefix}_smoothness"] = float(np.mean(ddx**2)) if ddx.size else 0.0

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

def rel_window_features(x, t0, prefix):
    keys = ["rel_mean","rel_std","rel_min","rel_max","rel_range","rel_slope","rel_vel_mean"]
    if x is None or len(x) != N_RESAMPLE or not np.isfinite(t0):
        return {f"{prefix}_{k}": np.nan for k in keys}
    i0 = int(np.clip(int(t0), 0, N_RESAMPLE - 1))
    lo = max(0, i0 - REL_PRE)
    hi = min(N_RESAMPLE, i0 + REL_POST + 1)
    w = x[lo:hi]
    if len(w) < 6:
        return {f"{prefix}_{k}": np.nan for k in keys}

    feats = {}
    feats[f"{prefix}_rel_mean"] = float(np.mean(w))
    feats[f"{prefix}_rel_std"] = float(np.std(w))
    feats[f"{prefix}_rel_min"] = float(np.min(w))
    feats[f"{prefix}_rel_max"] = float(np.max(w))
    feats[f"{prefix}_rel_range"] = float(np.max(w) - np.min(w))

    tt = np.linspace(0, 1, len(w))
    feats[f"{prefix}_rel_slope"] = float(np.polyfit(tt, w, 1)[0])

    dw = np.diff(w)
    feats[f"{prefix}_rel_vel_mean"] = float(np.mean(np.abs(dw))) if dw.size else 0.0
    return feats

# ----------------------------
# PID mean/std utilities (KEY)
# ----------------------------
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

def winsorize_z_by_pid(z_pred, pids, k=WINSOR_K):
    out = z_pred.copy().astype(float)
    for i, pid in enumerate(pids):
        kk = k * (PID5_K_MULT if int(pid) == 5 else 1.0)
        out[i] = np.clip(out[i], -kk, kk)
    return out

# ----------------------------
# Feature extraction
# ----------------------------
RELEASE_PARTS = ["wrist", "elbow", "shoulder"]
FINGER_DISTAL = ["thumb_distal", "index_distal", "middle_distal", "ring_distal", "pinky_distal"]

def make_feature_table(df, dom_map):
    rows = []
    shoulder_widths = []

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

        shoulder_widths.append(shoulder_width)
        feats["shot_scale_shoulder_width"] = float(shoulder_width)
        feats["shot_theta"] = float(theta)

        # dominant arm chain (center + scale + rotate)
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
                xR = np.array([], dtype=float); yR = np.array([], dtype=float); z = np.array([], dtype=float)

            chain[(part, "xR")] = xR
            chain[(part, "yR")] = yR
            chain[(part, "z")]  = z

            feats.update(seq_features(xR, prefix=f"{part}_xR"))
            feats.update(seq_features(yR, prefix=f"{part}_yR"))
            feats.update(seq_features(z,  prefix=f"{part}_z"))

        # relative features
        def rel(a, b, axname):
            A = chain.get((a, axname), np.array([], dtype=float))
            B = chain.get((b, axname), np.array([], dtype=float))
            if len(A) == N_RESAMPLE and len(B) == N_RESAMPLE:
                return A - B
            return np.array([], dtype=float)

        for axname in ["xR", "yR", "z"]:
            feats.update(seq_features(rel("wrist","elbow",axname), prefix=f"rel_we_{axname}"))
            feats.update(seq_features(rel("elbow","shoulder",axname), prefix=f"rel_es_{axname}"))
            feats.update(seq_features(rel("wrist","shoulder",axname), prefix=f"rel_ws_{axname}"))

        # Release proxy: peak of 3D wrist speed
        wx = chain.get(("wrist","xR"), np.array([], dtype=float))
        wy = chain.get(("wrist","yR"), np.array([], dtype=float))
        wz = chain.get(("wrist","z"),  np.array([], dtype=float))

        t0 = np.nan
        if len(wx) == N_RESAMPLE and len(wy) == N_RESAMPLE and len(wz) == N_RESAMPLE:
            dx = np.diff(wx); dy = np.diff(wy); dz = np.diff(wz)
            sp3 = np.sqrt(dx*dx + dy*dy + dz*dz)
            t0 = float(np.argmax(sp3) + 1) if sp3.size else np.nan

        feats.update(rel_window_features(wz, t0, prefix="relwin_wrist_z"))
        feats.update(rel_window_features(chain.get(("elbow","z"), np.array([], dtype=float)), t0, prefix="relwin_elbow_z"))
        feats.update(rel_window_features(chain.get(("shoulder","z"), np.array([], dtype=float)), t0, prefix="relwin_shoulder_z"))

        # wrist z velocity + acceleration at release
        w_zvel = np.nan
        w_zacc = np.nan
        if len(wz) == N_RESAMPLE and np.isfinite(t0):
            i = int(np.clip(int(t0), 2, N_RESAMPLE - 3))
            dz1 = wz[i] - wz[i-1]
            dz2 = wz[i+1] - wz[i]
            w_zvel = float(0.5 * (dz1 + dz2))
            w_zacc = float(dz2 - dz1)
        feats["wrist_zvel_at_release"] = w_zvel
        feats["wrist_zacc_at_release"] = w_zacc

        # finger-to-wrist release features
        finger_z_list = []
        finger_zvel_list = []
        if np.isfinite(t0):
            i = int(np.clip(int(t0), 2, N_RESAMPLE - 3))
            for f in FINGER_DISTAL:
                j = f"{D}_{f}"
                fz = resample_1d(parse_list(r.get(f"{j}_z")))
                if len(fz) == N_RESAMPLE:
                    fz = (fz - az) / shoulder_width
                    finger_z_list.append(fz)

                    dz1 = fz[i] - fz[i-1]
                    dz2 = fz[i+1] - fz[i]
                    finger_zvel_list.append(float(0.5 * (dz1 + dz2)))

        if finger_z_list and len(wz) == N_RESAMPLE and np.isfinite(t0):
            i = int(np.clip(int(t0), 2, N_RESAMPLE - 3))
            F = np.vstack(finger_z_list)

            f_mean_at_rel = float(np.mean(F[:, i]))
            f_peak_mean = float(np.mean(np.max(F, axis=1)))
            f_range_mean = float(np.mean(np.max(F, axis=1) - np.min(F, axis=1)))

            w_at_rel = float(wz[i])
            w_peak = float(np.max(wz))
            w_range = float(np.max(wz) - np.min(wz)) + EPS

            feats["finger_mean_z_at_rel_minus_wrist"] = f_mean_at_rel - w_at_rel
            feats["finger_mean_z_peak_minus_wrist_peak"] = f_peak_mean - w_peak
            feats["finger_mean_z_range_over_wrist_range"] = f_range_mean / w_range
            feats["finger_spread_z_at_rel"] = float(np.max(F[:, i]) - np.min(F[:, i]))
            feats["finger_mean_zvel_at_rel"] = float(np.mean(finger_zvel_list)) if finger_zvel_list else np.nan
        else:
            feats["finger_mean_z_at_rel_minus_wrist"] = np.nan
            feats["finger_mean_z_peak_minus_wrist_peak"] = np.nan
            feats["finger_mean_z_range_over_wrist_range"] = np.nan
            feats["finger_spread_z_at_rel"] = np.nan
            feats["finger_mean_zvel_at_rel"] = np.nan

        rows.append(feats)

    X = pd.DataFrame(rows)
    pids = X["participant_id"].astype(int).values
    X = X.drop(columns=["participant_id"])
    X = median_impute_df(X)
    X.attrs["pids"] = pids

    log(f"shoulder_width median={np.median(shoulder_widths):.4f} min={np.min(shoulder_widths):.4f} max={np.max(shoulder_widths):.4f}")
    return X

def add_participant_onehot(X, pids, known_pids):
    X = X.copy()
    for pid in known_pids:
        X[f"pid_{pid}"] = (pids == pid).astype(float)
    return X

# ----------------------------
# OOF (GroupKFold)
# ----------------------------
def run_oof(train_df, X_train, y, pids_train, hgb_params):
    gkf = GroupKFold(n_splits=min(5, len(np.unique(pids_train))))
    oof_pred = np.full(len(y), np.nan, dtype=float)

    for fold, (tr, va) in enumerate(gkf.split(X_train, y, groups=pids_train), start=1):
        means, stds, glob_mean, glob_std = compute_pid_mean_std(y[tr], pids_train[tr])

        base_tr  = pid_mean_arr(pids_train[tr], means, glob_mean)
        scale_tr = pid_std_arr(pids_train[tr], stds, glob_std)
        y_tr_z = (y[tr] - base_tr) / scale_tr

        model = HistGradientBoostingRegressor(**hgb_params)
        model.fit(X_train.iloc[tr], y_tr_z)

        pred_z = model.predict(X_train.iloc[va])
        if USE_Z_WINSORIZE:
            pred_z = winsorize_z_by_pid(pred_z, pids_train[va], k=WINSOR_K)

        base_va  = pid_mean_arr(pids_train[va], means, glob_mean)
        scale_va = pid_std_arr(pids_train[va], stds, glob_std)
        pred = base_va + scale_va * pred_z

        oof_pred[va] = pred
        mse_fold = mean_squared_error(y[va], pred)
        log(f"[OOF] fold {fold} | n_va={len(va)} | mse={mse_fold:.6f}")

    if np.isnan(oof_pred).any():
        raise RuntimeError("OOF predictions contain NaNs.")

    out = pd.DataFrame({
        "id": train_df["id"].values,
        "participant_id": train_df["participant_id"].astype(int).values,
        "y_true": y.astype(float),
        "pred_oof": oof_pred.astype(float),
    })
    out["resid"] = out["y_true"] - out["pred_oof"]

    out_path = OOF_DIR / "depth_v10_pidstd__oof.csv"
    out.to_csv(out_path, index=False)

    mse_all = float(mean_squared_error(out["y_true"].values, out["pred_oof"].values))
    log(f"[OOF] saved: {out_path}")
    log(f"[OOF] overall mse: {mse_all:.6f}")

    log("\n[OOF] Per-participant residual stats:")
    for pid, g in out.groupby("participant_id"):
        log(f"  pid={pid} | n={len(g)} | resid_mean={g['resid'].mean():.3f} | resid_std={g['resid'].std():.3f} | mse={mean_squared_error(g['y_true'], g['pred_oof']):.3f}")

# ----------------------------
# Main
# ----------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["train", "oof"], default="train")
    args = parser.parse_args()

    t0 = time.time()
    log("=== Loading data ===")
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    sub = pd.read_csv(SUB_TEMPLATE_PATH)

    # dominant hand (from src/utils)
    dom_df = pd.read_csv(DOM_HAND_PATH)
    dom_map = dict(zip(dom_df["participant_id"].astype(int),
                       dom_df["dominant_hand"]))

    log("\n=== Building feature tables (v10 pid-std) ===")
    X_train = make_feature_table(train, dom_map)
    pids_train = X_train.attrs["pids"]
    y = train["depth"].values.astype(float)

    X_test = make_feature_table(test, dom_map)
    pids_test = X_test.attrs["pids"]

    X_test = X_test.reindex(columns=X_train.columns)
    X_test = median_impute_df(X_test)

    uniq_train_pids = np.unique(pids_train)
    X_train = add_participant_onehot(X_train, pids_train, uniq_train_pids)
    X_test = add_participant_onehot(X_test, pids_test, uniq_train_pids)

    log(f"X_train: {X_train.shape} | X_test: {X_test.shape}")

    hgb_params = dict(
        loss="absolute_error",
        learning_rate=0.06,
        max_depth=4,
        max_iter=700,
        min_samples_leaf=18,
        random_state=RANDOM_STATE
    )

    # -------- OOF MODE --------
    if args.mode == "oof":
        log("\n=== OOF (GroupKFold) ===")
        run_oof(train, X_train, y, pids_train, hgb_params)
        log(f"\nRuntime (oof): {time.time() - t0:.1f}s")
        return

    # -------- TRAIN MODE --------
    means, stds, glob_mean, glob_std = compute_pid_mean_std(y, pids_train)

    base_tr  = pid_mean_arr(pids_train, means, glob_mean)
    scale_tr = pid_std_arr(pids_train, stds, glob_std)
    y_z = (y - base_tr) / scale_tr

    log("\n=== Training (PID-standardized residuals) robust HGB ===")
    model = HistGradientBoostingRegressor(**hgb_params)
    model.fit(X_train, y_z)

    pred_z = model.predict(X_test)
    if USE_Z_WINSORIZE:
        pred_z = winsorize_z_by_pid(pred_z, pids_test, k=WINSOR_K)

    base_te  = pid_mean_arr(pids_test, means, glob_mean)
    scale_te = pid_std_arr(pids_test, stds, glob_std)
    pred_depth = base_te + scale_te * pred_z

    scaled_depth = clip01(scale_minmax(pred_depth, DEPTH_MIN, DEPTH_MAX))
    sub["scaled_depth"] = scaled_depth

    out_sub = SUB_DIR / "baseline_depth_v10robust_pid.csv"
    sub.to_csv(out_sub, index=False)

    log(f"Saved submission -> {out_sub}")
    log(f"Runtime: {time.time() - t0:.1f}s")

if __name__ == "__main__":
    main()