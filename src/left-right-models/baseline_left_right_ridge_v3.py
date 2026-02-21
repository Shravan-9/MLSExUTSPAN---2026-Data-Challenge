# src/baseline_left_right_v3.py
"""
Baseline Left-Right Model v3 (stronger + still practical)

Upgrades vs v2:
- Use both X and Y sequences (dominant, non-dominant, asymmetry)
- Add 2D magnitude sequences (sqrt(x^2 + y^2))
- Add phase/timing features via cross-correlation lag
- Add frequency-domain features (FFT energy ratios + dominant frequency)
- Add a nonlinear model (HistGradientBoostingRegressor) and ensemble with Ridge
- Keep leakage-safe participant-mean residual correction

Outputs:
- submissions/inputs/left-right/baseline_left_right_v3.csv

NEW (safe): --mode train|oof
- train: unchanged behavior (writes submission)
- oof: writes outputs/oof/left_right_v3__oof.csv (OOF preds + residuals) and exits (no submission)
"""

import ast
import argparse
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold, GroupKFold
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
N_RESAMPLE = 60          # slightly higher resolution than v2
LATE_FRAC = 0.25

# Ensemble weight (Ridge vs HGB)
W_RIDGE = 0.5

# -----------------------------
# Utils
# -----------------------------
def parse_list(cell):
    """Parse a list-like string into np.array(float). Median-impute NaNs inside the sequence."""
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


def seq_features(x: np.ndarray, prefix: str) -> dict:
    """Global + velocity + smoothness + late(release window) features."""
    keys = [
        "mean","std","min","max","range","t_peak",
        "vel_mean","vel_std","vel_max",
        "smoothness",
        "late_mean","late_std","late_min","late_max","late_range",
        "late_vel_mean","late_vel_max"
    ]
    if x is None or len(x) < 5:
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

    ddx = np.diff(x, n=2)
    feats[f"{prefix}_smoothness"] = float(np.mean(ddx**2)) if ddx.size else 0.0

    late = _late_window(x)
    feats[f"{prefix}_late_mean"] = float(np.mean(late))
    feats[f"{prefix}_late_std"] = float(np.std(late))
    feats[f"{prefix}_late_min"] = float(np.min(late))
    feats[f"{prefix}_late_max"] = float(np.max(late))
    feats[f"{prefix}_late_range"] = float(np.max(late) - np.min(late))

    dlate = np.diff(late)
    adlate = np.abs(dlate)
    feats[f"{prefix}_late_vel_mean"] = float(np.mean(adlate)) if adlate.size else 0.0
    feats[f"{prefix}_late_vel_max"] = float(np.max(adlate)) if adlate.size else 0.0

    return feats


def fft_features(x: np.ndarray, prefix: str) -> dict:
    """
    Very light frequency features:
    - total energy
    - low vs high frequency energy ratio
    - dominant frequency index (normalized)
    """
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
    """
    Cross-correlation lag features:
    - lag_at_max_corr (normalized to [-1,1])
    - max_corr (normalized)
    """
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


# -----------------------------
# Feature extraction
# -----------------------------
DOM_JOINTS = ["wrist", "elbow", "shoulder"]
ASYM_JOINTS = ["wrist", "shoulder", "hip", "ankle"]  # right - left
REL_PAIRS = [("wrist", "shoulder"), ("elbow", "shoulder"), ("wrist", "elbow")]

def extract_features(df: pd.DataFrame, dom_hand_map: dict) -> pd.DataFrame:
    rows = []

    for _, row in df.iterrows():
        pid = int(row["participant_id"])
        dom = dom_hand_map.get(pid, "right")

        D = "right" if dom == "right" else "left"
        N = "left" if dom == "right" else "right"

        feats = {}
        feats["participant_id"] = pid

        dom_xy = {}

        for j in DOM_JOINTS:
            x = resample_1d(parse_list(row.get(f"{D}_{j}_x")))
            y = resample_1d(parse_list(row.get(f"{D}_{j}_y")))
            dom_xy[(j, "x")] = x
            dom_xy[(j, "y")] = y

            feats.update(seq_features(x, prefix=f"dom_{j}_x"))
            feats.update(seq_features(y, prefix=f"dom_{j}_y"))

            if len(x) == N_RESAMPLE and len(y) == N_RESAMPLE:
                mag = np.sqrt(x**2 + y**2)
            else:
                mag = np.array([], dtype=float)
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

            if len(xr) == N_RESAMPLE and len(xl) == N_RESAMPLE:
                ax = xr - xl
            else:
                ax = np.array([], dtype=float)

            if len(yr) == N_RESAMPLE and len(yl) == N_RESAMPLE:
                ay = yr - yl
            else:
                ay = np.array([], dtype=float)

            if len(ax) == N_RESAMPLE and len(ay) == N_RESAMPLE:
                amag = np.sqrt(ax**2 + ay**2)
            else:
                amag = np.array([], dtype=float)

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

            rx = xa - xb if (len(xa) == N_RESAMPLE and len(xb) == N_RESAMPLE) else np.array([], dtype=float)
            ry = ya - yb if (len(ya) == N_RESAMPLE and len(yb) == N_RESAMPLE) else np.array([], dtype=float)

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
    pid_dummies = pd.get_dummies(X["participant_id"], prefix="pid", dtype=float)
    X = pd.concat([X.drop(columns=["participant_id"]), pid_dummies], axis=1)

    return median_impute_df(X)


# -----------------------------
# CV with leakage-safe participant mean correction
# -----------------------------
def _fit_predict_resid_models(X_tr, y_tr_resid, X_va, ridge_alpha, hgb_params):
    ridge = Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=ridge_alpha, random_state=RANDOM_STATE))
    ])
    ridge.fit(X_tr, y_tr_resid)
    pred_r = ridge.predict(X_va)

    hgb = HistGradientBoostingRegressor(
        random_state=RANDOM_STATE,
        **hgb_params
    )
    hgb.fit(X_tr, y_tr_resid)
    pred_h = hgb.predict(X_va)

    return W_RIDGE * pred_r + (1.0 - W_RIDGE) * pred_h


def cv_eval(X, y, pids, ridge_alpha_grid, hgb_grid):
    results = []

    kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    gkf = GroupKFold(n_splits=min(5, len(np.unique(pids))))

    for alpha in ridge_alpha_grid:
        for hgb_params in hgb_grid:
            kfold_mses = []
            for tr, va in kf.split(X):
                means = pd.Series(y[tr]).groupby(pids[tr]).mean()
                global_mean = float(np.mean(y[tr]))

                y_tr_resid = y[tr] - np.array([float(means.get(pid, global_mean)) for pid in pids[tr]])

                pred_resid = _fit_predict_resid_models(
                    X.iloc[tr], y_tr_resid, X.iloc[va],
                    ridge_alpha=alpha,
                    hgb_params=hgb_params
                )
                mean_va = np.array([float(means.get(pid, global_mean)) for pid in pids[va]])
                pred = pred_resid + mean_va
                kfold_mses.append(mean_squared_error(y[va], pred))

            group_mses = []
            for tr, va in gkf.split(X, y, groups=pids):
                means = pd.Series(y[tr]).groupby(pids[tr]).mean()
                global_mean = float(np.mean(y[tr]))

                y_tr_resid = y[tr] - np.array([float(means.get(pid, global_mean)) for pid in pids[tr]])

                pred_resid = _fit_predict_resid_models(
                    X.iloc[tr], y_tr_resid, X.iloc[va],
                    ridge_alpha=alpha,
                    hgb_params=hgb_params
                )
                mean_va = np.array([float(means.get(pid, global_mean)) for pid in pids[va]])
                pred = pred_resid + mean_va
                group_mses.append(mean_squared_error(y[va], pred))

            results.append({
                "ridge_alpha": alpha,
                "hgb_params": str(hgb_params),
                "kfold_mse_mean": float(np.mean(kfold_mses)),
                "kfold_mse_std": float(np.std(kfold_mses)),
                "groupkfold_mse_mean": float(np.mean(group_mses)),
                "groupkfold_mse_std": float(np.std(group_mses)),
            })

    df = pd.DataFrame(results)
    return df.sort_values("groupkfold_mse_mean")


def run_oof(train_df, X, y, pids, best_alpha, best_hgb):
    gkf = GroupKFold(n_splits=min(5, len(np.unique(pids))))
    oof_pred = np.full(len(y), np.nan, dtype=float)

    for fold, (tr, va) in enumerate(gkf.split(X, y, groups=pids), start=1):
        means = pd.Series(y[tr]).groupby(pids[tr]).mean()
        global_mean = float(np.mean(y[tr]))

        y_tr_resid = y[tr] - np.array([float(means.get(pid, global_mean)) for pid in pids[tr]])

        pred_resid = _fit_predict_resid_models(
            X.iloc[tr], y_tr_resid, X.iloc[va],
            ridge_alpha=best_alpha,
            hgb_params=best_hgb
        )
        mean_va = np.array([float(means.get(pid, global_mean)) for pid in pids[va]])
        pred = pred_resid + mean_va
        oof_pred[va] = pred

        mse = mean_squared_error(y[va], pred)
        print(f"[OOF] fold {fold} | n_va={len(va)} | mse={mse:.6f}")

    if np.isnan(oof_pred).any():
        raise RuntimeError("OOF predictions contain NaNs.")

    out = pd.DataFrame({
        "id": train_df["id"].values if "id" in train_df.columns else np.arange(len(train_df)),
        "participant_id": train_df["participant_id"].astype(int).values,
        "y_true": y.astype(float),
        "pred_oof": oof_pred.astype(float),
    })
    out["resid"] = out["y_true"] - out["pred_oof"]

    out_path = OOF_DIR / "left_right_v3__oof.csv"
    out.to_csv(out_path, index=False)

    mse_all = float(mean_squared_error(out["y_true"].values, out["pred_oof"].values))
    print(f"[OOF] saved: {out_path}")
    print(f"[OOF] overall mse: {mse_all:.6f}")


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

    X = extract_features(train, dom_map)
    y = train["left_right"].values.astype(float)
    pids = train["participant_id"].values.astype(int)

    ridge_alpha_grid = [0.1, 1.0, 3.0, 10.0, 30.0]
    hgb_grid = [
        {"max_depth": 3, "learning_rate": 0.06, "max_iter": 300, "min_samples_leaf": 20},
        {"max_depth": 3, "learning_rate": 0.08, "max_iter": 250, "min_samples_leaf": 20},
        {"max_depth": 4, "learning_rate": 0.06, "max_iter": 300, "min_samples_leaf": 25},
    ]

    cv_df = cv_eval(X, y, pids, ridge_alpha_grid, hgb_grid)
    print(cv_df.head(10))

    best = cv_df.iloc[0]
    best_alpha = float(best["ridge_alpha"])
    best_hgb = ast.literal_eval(best["hgb_params"])
    print("Best ridge alpha:", best_alpha)
    print("Best hgb params:", best_hgb)

    # ---- OOF mode: save and exit ----
    if args.mode == "oof":
        run_oof(train, X, y, pids, best_alpha, best_hgb)
        return

    # Fit final residual models on full train
    full_means = pd.Series(y).groupby(pids).mean()
    global_mean = float(np.mean(y))
    y_resid = y - np.array([float(full_means.get(pid, global_mean)) for pid in pids])

    ridge_final = Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=best_alpha, random_state=RANDOM_STATE)),
    ])
    ridge_final.fit(X, y_resid)

    hgb_final = HistGradientBoostingRegressor(random_state=RANDOM_STATE, **best_hgb)
    hgb_final.fit(X, y_resid)

    # Predict test residual + add means back
    X_test = extract_features(test, dom_map)
    test_pids = test["participant_id"].values.astype(int)
    test_mean = np.array([float(full_means.get(pid, global_mean)) for pid in test_pids])

    pred_resid = W_RIDGE * ridge_final.predict(X_test) + (1.0 - W_RIDGE) * hgb_final.predict(X_test)
    preds = pred_resid + test_mean

    scaled_left_right = np.clip((preds + 16.0) / 32.0, 0.0, 1.0)

    sub = pd.DataFrame({
        "id": test["id"],
        "scaled_angle": 0.5,
        "scaled_depth": 0.5,
        "scaled_left_right": scaled_left_right,
    })

    out_path = SUB_DIR / "baseline_left_right_v3.csv"
    sub.to_csv(out_path, index=False)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
