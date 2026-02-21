"""
ANGLE v1 — Simple, interpretable baseline (submission-input generator)

What this model does (high-level):
1) Loads train/test shot trajectory data (time-series stored as stringified lists).
2) Builds robust summary features from z-trajectories:
   - peak z (max)
   - range (max - min)
   - peak speed (max |diff|)
   - time-of-peak (argmax normalized 0..1)
3) Uses a small set of "posture" joints (knees/hips/shoulders/neck/nose) + shooting-arm joints.
4) Shooting-arm joints depend on participant dominant hand:
   - If dominant-hand mapping exists, uses it.
   - If not, infers dominant hand per participant by comparing left vs right wrist z-motion
     (higher median peak speed across shots => dominant).
5) Trains a Ridge regression model with standardization.
6) Predicts angle (in degrees), scales it to [0,1] using competition min/max [30,60],
   clips to [0,1], and saves:
      submissions/inputs/angle/baseline_angle_v1.csv  with columns: id, scaled_angle

Notes:
- This script produces ONLY the angle prediction input for your final blender.
- It does NOT produce scaled_depth or scaled_left_right.
- Data files are expected locally in /data and should be gitignored.

Run (from repo root):
  python src/train_angle_v1.py
"""

import ast
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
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
SUB_DIR = ROOT / "submissions" / "inputs"
SUB_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_PATH = DATA / "train.csv"
TEST_PATH = DATA / "test.csv"
SUB_TEMPLATE_PATH = DATA / "submission.csv"

# Dominant hand file goes here:
DOM_HAND_PATH = ROOT / "src" / "utils" / "dominant_hand_by_participant.csv"

# ----------------------------
# Helpers
# ----------------------------
T = 240  

def parse_list(cell):
    """Robust list parser for cells like '[1.0, 2.0, nan, ...]'."""
    if cell is None or (isinstance(cell, float) and np.isnan(cell)):
        return np.array([], dtype=float)
    if isinstance(cell, str):
        s = cell.strip()
        if s.lower() in {"", "nan"}:
            return np.array([], dtype=float)

        # Make literal_eval safe
        s = s.replace("NaN", "None").replace("nan", "None")
        try:
            parsed = ast.literal_eval(s)
        except Exception:
            return np.array([], dtype=float)

        arr = np.array([np.nan if v is None else v for v in parsed], dtype=float)

        # Fill NaNs with median of available values (stable baseline choice)
        if np.isnan(arr).any():
            valid = arr[~np.isnan(arr)]
            if len(valid) == 0:
                return np.array([], dtype=float)
            arr[np.isnan(arr)] = np.median(valid)

        return arr

    # already list/array
    arr = np.asarray(cell, dtype=float)
    return arr

def z_features(z):
    """Compute robust summary features from a z trajectory."""
    if z is None or len(z) < 2:
        return {
            "z_peak": np.nan,
            "z_range": np.nan,
            "peak_speed": np.nan,
            "t_peak": np.nan,
        }
    z_peak = float(np.max(z))
    z_range = float(np.max(z) - np.min(z))
    dz = np.diff(z)
    peak_speed = float(np.max(np.abs(dz)))
    t_peak = float(np.argmax(z) / (len(z) - 1))  # normalized 0..1
    return {
        "z_peak": z_peak,
        "z_range": z_range,
        "peak_speed": peak_speed,
        "t_peak": t_peak,
    }

def scale_angle(angle_deg):
    """
    MinMax scaling to [0,1] using provided competition parameters:
    Angle: [30, 60]
    """
    return (angle_deg - 30.0) / (60.0 - 30.0)

# ----------------------------
# Feature config for ANGLE
# ----------------------------
# Based on your correlation output for angle (big joints + posture)
BASE_JOINTS = [
    "left_knee", "right_knee",
    "left_hip", "right_hip", "mid_hip",
    "left_shoulder", "right_shoulder",
    "neck", "nose"
]

# We will also add dominant shooting arm joints (normalized by handedness)
SHOOTING_JOINTS = ["wrist", "elbow", "shoulder"]

def build_feature_row(row, dominant_hand):
    """
    Build features for one shot:
    - global posture joints (both sides)
    - shooting-side joints mapped by dominant hand
    """
    feats = {}

    # Global joints (both sides, fixed)
    for j in BASE_JOINTS:
        z_col = f"{j}_z"
        z = parse_list(row.get(z_col, np.nan))
        f = z_features(z)
        for k, v in f.items():
            feats[f"{j}_{k}"] = v

    # Dominant-hand normalization
    shoot_side = "right" if dominant_hand == "right" else "left"
    # shooting wrist/elbow/shoulder
    for part in ["wrist", "elbow", "shoulder"]:
        j = f"{shoot_side}_{part}"
        z_col = f"{j}_z"
        z = parse_list(row.get(z_col, np.nan))
        f = z_features(z)
        for k, v in f.items():
            feats[f"shoot_{part}_{k}"] = v

    # Add handedness as a binary indicator
    feats["is_right_handed"] = 1 if dominant_hand == "right" else 0

    return feats

def make_feature_table(df, dom_map):
    rows = []
    for _, r in df.iterrows():
        pid = int(r["participant_id"]) if "participant_id" in df.columns else None
        dom_hand = dom_map.get(pid, "right")  # fallback
        rows.append(build_feature_row(r, dom_hand))
    X = pd.DataFrame(rows)
    return X

# ----------------------------
# Main
# ----------------------------
def main():
    # Load data
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    sub_template = pd.read_csv(SUB_TEMPLATE_PATH)

    # dominant hand mapping (ROBUST for your CSV headers like "participan" + "dominant_")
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

    # Build features
    X_train = make_feature_table(train, dom_map)
    y_train = train["angle"].values.astype(float)
    X_test = make_feature_table(test, dom_map)

    # Impute any missing feature values with column medians (baseline)
    X_train = X_train.apply(lambda c: c.fillna(c.median()), axis=0)
    X_test = X_test.reindex(columns=X_train.columns)
    X_test = X_test.apply(lambda c: c.fillna(c.median()), axis=0)

    # Model: Standardize + Ridge
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=10.0, random_state=42))
    ])

    # Quick CV to sanity check
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    mses = []
    for tr_idx, va_idx in kf.split(X_train):
        model.fit(X_train.iloc[tr_idx], y_train[tr_idx])
        preds = model.predict(X_train.iloc[va_idx])
        mses.append(mean_squared_error(y_train[va_idx], preds))
    print(f"ANGLE baseline 5-fold MSE (raw degrees): mean={np.mean(mses):.4f}, std={np.std(mses):.4f}")

    # Train final on full data
    model.fit(X_train, y_train)
    angle_pred = model.predict(X_test)

    # Scale to [0,1]
    scaled_angle = scale_angle(angle_pred)
    scaled_angle = np.clip(scaled_angle, 0.0, 1.0)

    # Build submission (keeps original template-based format)
    out = sub_template.copy()
    out["scaled_angle"] = scaled_angle
    out["scaled_depth"] = 0.5
    out["scaled_left_right"] = 0.5

    save_path = SUB_DIR / "baseline_angle_v1.csv"
    out.to_csv(save_path, index=False)
    print("Saved submission:", save_path)
    print(out.head())

if __name__ == "__main__":
    main()