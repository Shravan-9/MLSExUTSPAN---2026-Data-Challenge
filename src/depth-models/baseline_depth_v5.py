# src/baseline_depth_v5.py
"""
Baseline Depth Model v5 (new direction: invariances + nonlinear + release-aligned)

Key upgrades vs v1-v4
1) Shot-centered coordinate hygiene (big for depth)
   - Center on mid_hip per frame
   - Scale by shoulder width (median over time)
   - Rotate XY so shoulder line aligns with +x

2) Kinematics beyond z-only
   - Use rotated x,y AND z for dominant wrist/elbow/shoulder
   - Add acceleration + late slope
   - Add release-aligned window features around a wrist-speed proxy

3) Nonlinear model + optional blend
   - HistGradientBoostingRegressor tuned with GroupKFold
   - Optional Ridge blend weight

Outputs:
- submissions/inputs/depth/baseline_depth_v3.csv

NEW (safe): --mode train|oof
- train: unchanged behavior (still writes submission)
- oof: writes OOF preds + residuals to outputs/oof/depth_v3__oof.csv (does NOT write submission)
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
from sklearn.model_selection import KFold, GroupKFold
from sklearn.metrics import mean_squared_error
from sklearn.ensemble import HistGradientBoostingRegressor

# ----------------------------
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

# release-aligned window around proxy index
REL_PRE = 6
REL_POST = 6

# ----------------------------
# Helpers
# ----------------------------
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

    # late slope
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

def median_impute_df(X):
    X = X.copy()
    for c in X.columns:
        if X[c].isna().any():
            X[c] = X[c].fillna(X[c].median())
    return X

# ----------------------------
# Feature extraction (v3)
# ----------------------------
RELEASE_PARTS = ["wrist", "elbow", "shoulder"]

def make_feature_table(df, dom_map):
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

        # get dominant chain sequences (center + scale + rotate)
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
                xR = np.array([], dtype=float)
                yR = np.array([], dtype=float)
                z  = np.array([], dtype=float)

            chain[(part, "xR")] = xR
            chain[(part, "yR")] = yR
            chain[(part, "z")]  = z

            feats.update(seq_features(xR, prefix=f"{part}_xR"))
            feats.update(seq_features(yR, prefix=f"{part}_yR"))
            feats.update(seq_features(z,  prefix=f"{part}_z"))

        # relative 3D-ish proxies (on z, and also xR/yR)
        def rel(a, b, axname):
            A = chain.get((a, axname), np.array([], dtype=float))
            B = chain.get((b, axname), np.array([], dtype=float))
            if len(A) == N_RESAMPLE and len(B) == N_RESAMPLE:
                return A - B
            return np.array([], dtype=float)

        for axname in ["xR","yR","z"]:
            feats.update(seq_features(rel("wrist","elbow",axname), prefix=f"rel_we_{axname}"))
            feats.update(seq_features(rel("elbow","shoulder",axname), prefix=f"rel_es_{axname}"))
            feats.update(seq_features(rel("wrist","shoulder",axname), prefix=f"rel_ws_{axname}"))

        # release proxy = wrist speed peak on z (depth is z-ish)
        wz = chain.get(("wrist","z"), np.array([], dtype=float))
        t0 = np.nan
        if len(wz) == N_RESAMPLE:
            vel = np.abs(np.diff(wz))
            t0 = float(np.argmax(vel) + 1) if vel.size else np.nan

        # release-window features around proxy
        feats.update(rel_window_features(wz, t0, prefix="relwin_wrist_z"))
        feats.update(rel_window_features(chain.get(("elbow","z"), np.array([], dtype=float)), t0, prefix="relwin_elbow_z"))
        feats.update(rel_window_features(chain.get(("shoulder","z"), np.array([], dtype=float)), t0, prefix="relwin_shoulder_z"))

        rows.append(feats)

    X = pd.DataFrame(rows)
    pids = X["participant_id"].astype(int).values
    X = X.drop(columns=["participant_id"])
    X = median_impute_df(X)
    X.attrs["pids"] = pids
    return X

# ----------------------------
# CV / model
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

def cv_eval(X, y, pids, ridge_grid, hgb_grid, w_grid):
    kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    gkf = GroupKFold(n_splits=min(5, len(np.unique(pids))))

    rows = []
    for a in ridge_grid:
        for hp in hgb_grid:
            for w in w_grid:
                km, gm = [], []
                # KFold
                for tr, va in kf.split(X):
                    means = pd.Series(y[tr]).groupby(pids[tr]).mean()
                    glob = float(np.mean(y[tr]))
                    y_res = y[tr] - np.array([float(means.get(pid, glob)) for pid in pids[tr]])
                    pred_res = fit_predict_blend(X.iloc[tr], y_res, X.iloc[va], a, hp, w)
                    pred = pred_res + np.array([float(means.get(pid, glob)) for pid in pids[va]])
                    km.append(mean_squared_error(y[va], pred))
                # GroupKFold
                for tr, va in gkf.split(X, y, groups=pids):
                    means = pd.Series(y[tr]).groupby(pids[tr]).mean()
                    glob = float(np.mean(y[tr]))
                    y_res = y[tr] - np.array([float(means.get(pid, glob)) for pid in pids[tr]])
                    pred_res = fit_predict_blend(X.iloc[tr], y_res, X.iloc[va], a, hp, w)
                    pred = pred_res + np.array([float(means.get(pid, glob)) for pid in pids[va]])
                    gm.append(mean_squared_error(y[va], pred))

                rows.append({
                    "ridge_alpha": float(a),
                    "w_ridge": float(w),
                    "hgb_params": str(hp),
                    "kfold_mse_mean": float(np.mean(km)),
                    "groupkfold_mse_mean": float(np.mean(gm)),
                })

    df = pd.DataFrame(rows).sort_values("groupkfold_mse_mean")
    return df

def run_oof(train_df, X, y, pids, best_alpha, best_w, best_hgb):
    """
    OOF uses GroupKFold only (the realistic split for Kaggle here).
    Writes: outputs/oof/depth_v3__oof.csv
    Columns: id, participant_id, y_true, pred_oof, resid
    """
    gkf = GroupKFold(n_splits=min(5, len(np.unique(pids))))
    oof_pred = np.full(len(y), np.nan, dtype=float)

    for fold, (tr, va) in enumerate(gkf.split(X, y, groups=pids), start=1):
        means = pd.Series(y[tr]).groupby(pids[tr]).mean()
        glob = float(np.mean(y[tr]))
        y_res = y[tr] - np.array([float(means.get(pid, glob)) for pid in pids[tr]])

        pred_res = fit_predict_blend(
            X.iloc[tr], y_res, X.iloc[va],
            ridge_alpha=best_alpha, hgb_params=best_hgb, w_ridge=best_w
        )
        pred = pred_res + np.array([float(means.get(pid, glob)) for pid in pids[va]])
        oof_pred[va] = pred

        mse = mean_squared_error(y[va], pred)
        print(f"[OOF] fold {fold} | n_va={len(va)} | mse={mse:.6f}")

    if np.isnan(oof_pred).any():
        raise RuntimeError("OOF predictions contain NaNs. Something went wrong with splitting or prediction.")

    out = pd.DataFrame({
        "id": train_df["id"].values if "id" in train_df.columns else np.arange(len(train_df)),
        "participant_id": train_df["participant_id"].astype(int).values,
        "y_true": y.astype(float),
        "pred_oof": oof_pred.astype(float),
    })
    out["resid"] = out["y_true"] - out["pred_oof"]

    out_path = OOF_DIR / "depth_v3__oof.csv"
    out.to_csv(out_path, index=False)

    mse_all = float(mean_squared_error(out["y_true"].values, out["pred_oof"].values))
    print(f"[OOF] saved: {out_path}")
    print(f"[OOF] overall mse: {mse_all:.6f}")

# ----------------------------
# Main
# ----------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["train", "oof"], default="train",
                        help="train = normal submission, oof = write OOF preds+residuals (no submission)")
    args = parser.parse_args()

    t0 = time.time()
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

    print("=== Building v5 feature tables (depth) ===")
    X_train = make_feature_table(train, dom_map)
    pids = X_train.attrs["pids"]
    y = train["depth"].values.astype(float)

    X_test = make_feature_table(test, dom_map)
    X_test = X_test.reindex(columns=X_train.columns)
    X_test = median_impute_df(X_test)

    print(f"Feature count: {X_train.shape[1]}")
    print(f"Train rows: {X_train.shape[0]} | Test rows: {X_test.shape[0]}")
    print(f"y(depth) stats: mean={y.mean():.4f} std={y.std():.4f} min={y.min():.4f} max={y.max():.4f}")

    # knobs (UNCHANGED)
    ridge_grid = [0.1, 1.0, 3.0, 10.0, 30.0]
    w_grid = [0.2, 0.4, 0.6, 0.8]
    hgb_grid = [
        {"max_depth": 3, "learning_rate": 0.06, "max_iter": 350, "min_samples_leaf": 20},
        {"max_depth": 4, "learning_rate": 0.06, "max_iter": 350, "min_samples_leaf": 25},
        {"max_depth": 4, "learning_rate": 0.05, "max_iter": 450, "min_samples_leaf": 30},
    ]

    print("\n=== Knobs ===")
    print("N_RESAMPLE =", N_RESAMPLE, "| LATE_FRAC =", LATE_FRAC, "| REL_PRE/POST =", REL_PRE, REL_POST)
    print("ridge_grid =", ridge_grid)
    print("w_grid =", w_grid)
    print("hgb_grid size =", len(hgb_grid))

    # CV search (UNCHANGED)
    cv_df = cv_eval(X_train, y, pids, ridge_grid, hgb_grid, w_grid)
    out_cv = OUT_DIR / "depth_v5_cv_results.csv"
    cv_df.to_csv(out_cv, index=False)

    print("\nTop 10 configs by GroupKFold:")
    print(cv_df.head(10).to_string(index=False))

    best = cv_df.iloc[0]
    best_alpha = float(best["ridge_alpha"])
    best_w = float(best["w_ridge"])
    best_hgb = ast.literal_eval(best["hgb_params"])

    print("\n=== Best config ===")
    print("best_alpha =", best_alpha)
    print("best_w_ridge =", best_w)
    print("best_hgb_params =", best_hgb)
    print("CV saved to:", out_cv)

    # ---- OOF mode: save OOF preds/residuals and exit (no submission written) ----
    if args.mode == "oof":
        run_oof(train, X_train, y, pids, best_alpha, best_w, best_hgb)
        print(f"Runtime (oof): {time.time() - t0:.1f}s")
        return

    # ---- Train mode: write submission input CSV ----
    full_means = pd.Series(y).groupby(pids).mean()
    glob = float(np.mean(y))
    y_resid = y - np.array([float(full_means.get(pid, glob)) for pid in pids])

    ridge_final = Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=best_alpha, random_state=RANDOM_STATE))
    ])
    ridge_final.fit(X_train, y_resid)

    hgb_final = HistGradientBoostingRegressor(random_state=RANDOM_STATE, **best_hgb)
    hgb_final.fit(X_train, y_resid)

    test_pids = test["participant_id"].astype(int).values
    test_mean = np.array([float(full_means.get(pid, glob)) for pid in test_pids])

    pred_resid = best_w * ridge_final.predict(X_test) + (1.0 - best_w) * hgb_final.predict(X_test)
    pred_depth = pred_resid + test_mean

    scaled_depth = clip01(scale_minmax(pred_depth, DEPTH_MIN, DEPTH_MAX))
    sub["scaled_depth"] = scaled_depth

    out_path = SUB_DIR / "baseline_depth_v5.csv"
    sub.to_csv(out_path, index=False)

    print("\nSaved submission to:", out_path)
    print(f"Runtime: {time.time() - t0:.1f}s")

if __name__ == "__main__":
    main()