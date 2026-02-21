# src/baseline_left_right_et_v1.py
"""
LEFT_RIGHT ExtraTrees Model v1 (Diversity Model)

Philosophy:
- Use strong v3-style global features
- Train ExtraTrees on residuals (participant-mean corrected)
- No boosting
- No guardrails
- Pure nonlinear interaction learner
- Designed for 10–15% blend weight

Outputs:
- submissions/inputs/left-right/baseline_left_right_et_v1.csv
"""

import ast
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_squared_error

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

RANDOM_STATE = 42
N_RESAMPLE = 60

# -----------------------------
# Feature Extraction (reuse v3 style)
# -----------------------------

def parse_list(cell):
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
        if valid.size > 0:
            arr[np.isnan(arr)] = np.median(valid)

    return arr


def resample_1d(x, n=N_RESAMPLE):
    if x is None or len(x) < 2:
        return np.array([], dtype=float)
    t_old = np.linspace(0, 1, len(x))
    t_new = np.linspace(0, 1, n)
    return np.interp(t_new, t_old, x)


def seq_basic(x, prefix):
    if x is None or len(x) < 8:
        return {f"{prefix}_mean": np.nan, f"{prefix}_std": np.nan}

    return {
        f"{prefix}_mean": float(np.mean(x)),
        f"{prefix}_std": float(np.std(x)),
        f"{prefix}_min": float(np.min(x)),
        f"{prefix}_max": float(np.max(x)),
        f"{prefix}_range": float(np.max(x) - np.min(x)),
    }


def extract_features(df, dom_map):
    rows = []

    for _, row in df.iterrows():
        pid = int(row["participant_id"])
        dom = dom_map.get(pid, "right")
        D = "right" if dom == "right" else "left"
        N = "left" if dom == "right" else "right"

        feats = {"participant_id": pid}

        for joint in ["wrist", "elbow", "shoulder"]:
            x = resample_1d(parse_list(row.get(f"{D}_{joint}_x")))
            y = resample_1d(parse_list(row.get(f"{D}_{joint}_y")))

            feats.update(seq_basic(x, f"dom_{joint}_x"))
            feats.update(seq_basic(y, f"dom_{joint}_y"))

        for joint in ["wrist", "shoulder"]:
            xr = resample_1d(parse_list(row.get(f"right_{joint}_x")))
            xl = resample_1d(parse_list(row.get(f"left_{joint}_x")))
            if len(xr) == N_RESAMPLE and len(xl) == N_RESAMPLE:
                asym = xr - xl
            else:
                asym = np.array([], dtype=float)

            feats.update(seq_basic(asym, f"{joint}_x_asym"))

        rows.append(feats)

    X = pd.DataFrame(rows)
    pid = X["participant_id"].astype(int)
    X = X.drop(columns=["participant_id"])

    # median impute
    for c in X.columns:
        if X[c].isna().any():
            X[c] = X[c].fillna(X[c].median())

    X["__pid__"] = pid.values
    return X


# -----------------------------
def main():
    print("\n=== Loading Data ===")
    train = pd.read_csv(DATA_PATH)
    test = pd.read_csv(TEST_PATH)
    dom_df = pd.read_csv(DOM_HAND_PATH)
    dom_map = dict(zip(dom_df.participant_id.astype(int), dom_df.dominant_hand))

    y = train["left_right"].values.astype(float)
    pids = train["participant_id"].values.astype(int)

    print("\n=== Extracting Features ===")
    X_train = extract_features(train, dom_map)
    X_test = extract_features(test, dom_map)

    print("Feature count:", X_train.shape[1] - 1)
    print("Train size:", len(X_train))
    print("Target mean:", y.mean())
    print("Target std:", y.std())
    print("Target min/max:", y.min(), y.max())

    X_train_feat = X_train.drop(columns=["__pid__"])
    X_test_feat = X_test.drop(columns=["__pid__"])

    # -----------------------------
    # Residual correction
    # -----------------------------
    means = pd.Series(y).groupby(pids).mean()
    global_mean = float(np.mean(y))
    y_resid = y - np.array([float(means.get(pid, global_mean)) for pid in pids])

    print("\n=== Training ExtraTrees ===")
    model = ExtraTreesRegressor(
        n_estimators=500,
        max_depth=6,
        min_samples_leaf=10,
        max_features=0.7,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    print("Hyperparameters:")
    print(model)

    model.fit(X_train_feat, y_resid)

    # -----------------------------
    # GroupKFold CV check
    # -----------------------------
    print("\n=== GroupKFold CV Evaluation ===")
    gkf = GroupKFold(n_splits=min(5, len(np.unique(pids))))
    mses = []

    for fold, (tr, va) in enumerate(gkf.split(X_train_feat, y, groups=pids), 1):
        means_tr = pd.Series(y[tr]).groupby(pids[tr]).mean()
        gm_tr = float(np.mean(y[tr]))
        y_tr_resid = y[tr] - np.array([float(means_tr.get(pid, gm_tr)) for pid in pids[tr]])

        m = ExtraTreesRegressor(
            n_estimators=500,
            max_depth=6,
            min_samples_leaf=10,
            max_features=0.7,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        m.fit(X_train_feat.iloc[tr], y_tr_resid)

        pred_resid = m.predict(X_train_feat.iloc[va])
        mean_va = np.array([float(means_tr.get(pid, gm_tr)) for pid in pids[va]])
        pred = pred_resid + mean_va

        mse = mean_squared_error(y[va], pred)
        mses.append(mse)
        print(f"Fold {fold} MSE:", mse)

    print("GroupKFold MSE Mean:", np.mean(mses))
    print("GroupKFold MSE Std:", np.std(mses))

    # -----------------------------
    # Final test prediction
    # -----------------------------
    print("\n=== Predicting Test ===")
    test_pids = test["participant_id"].values.astype(int)
    test_mean = np.array([float(means.get(pid, global_mean)) for pid in test_pids])

    pred_resid_test = model.predict(X_test_feat)
    preds = pred_resid_test + test_mean

    print("Test prediction mean:", preds.mean())
    print("Test prediction std:", preds.std())
    print("Test min/max:", preds.min(), preds.max())

    scaled = np.clip((preds + 16.0) / 32.0, 0.0, 1.0)

    sub = pd.DataFrame({
        "id": test["id"],
        "scaled_angle": 0.5,
        "scaled_depth": 0.5,
        "scaled_left_right": scaled,
    })

    out_path = SUB_DIR / "baseline_left_right_et_v1.csv"
    sub.to_csv(out_path, index=False)

    print("\nSaved:", out_path)


if __name__ == "__main__":
    main()