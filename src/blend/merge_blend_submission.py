import pandas as pd
from pathlib import Path

# =========================================================
# CLEAN FINAL BLEND SCRIPT (robust paths)
# - script location: src/blend/merge_blend_submission.py
# - expects model CSVs in:
#     submissions/inputs/angle/
#     submissions/inputs/depth/
#     submissions/inputs/left_right/
#   (also works if you put them directly in submissions/inputs/)
# - writes final submission to: submissions/submission_blended_final.csv
# =========================================================

# Repo root (because this file is in src/blend/)
BASE_DIR = Path(__file__).resolve().parents[2]

# Inputs live here
INPUT_BASE = BASE_DIR / "submissions" / "inputs"

# Final output (keep OUTSIDE inputs)
OUT_PATH = BASE_DIR / "submissions" / "submission_blended_final.csv"

# ---------------------------
# BLEND WEIGHTS (yours)
# ---------------------------
ANGLE_MODELS = [
    ("baseline_angle_v6.csv", 0.30),
    ("baseline_angle_v7.csv", 0.60),
    ("baseline_angle_v1.csv", 0.10),
]

DEPTH_MODELS = [
    ("baseline_depth_v10robust.csv", 0.60),
    ("baseline_depth_v5.csv", 0.30),
    ("baseline_depth_v12_freqsvr.csv", 0.10),
]

LR_MODELS = [
    ("baseline_left_right_v3.csv", 0.58),
    ("baseline_left_right_v6.csv", 0.22),
    ("baseline_left_right_et_v1.csv", 0.20),
]

# Safety
CLIP_TO_01 = True
PRINT_CORR = True


def resolve_input_path(filename: str, group: str) -> Path:
    """
    Tries to find a model csv in:
      submissions/inputs/<group>/<filename>
      submissions/inputs/<filename>
      submissions/<filename>   (fallback)
    """
    candidates = [
        INPUT_BASE / group / filename,
        INPUT_BASE / filename,
        BASE_DIR / "submissions" / filename,
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(
        "Missing file. Looked in:\n  - " + "\n  - ".join(str(c) for c in candidates)
    )


def load_df(filename: str, group: str) -> pd.DataFrame:
    path = resolve_input_path(filename, group)
    return pd.read_csv(path)


def normalize_weights(models):
    total = sum(w for _, w in models)
    if total <= 0:
        raise ValueError("Weights must sum to > 0")
    return [(f, w / total) for f, w in models]


def blend_column(models, col_name: str, label: str, group: str):
    models = normalize_weights(models)

    dfs = []
    for fn, w in models:
        df = load_df(fn, group)
        if "id" not in df.columns or col_name not in df.columns:
            raise ValueError(f"{fn} missing required columns: id, {col_name}")
        dfs.append((fn, w, df[["id", col_name]].copy()))

    # ID alignment
    base_id = dfs[0][2]["id"]
    for fn, _, d in dfs[1:]:
        if not (d["id"].values == base_id.values).all():
            raise ValueError(f"ID mismatch between {dfs[0][0]} and {fn}")

    # Correlation (optional)
    corr_df = None
    if PRINT_CORR and len(dfs) >= 2:
        tmp = pd.DataFrame({"id": base_id})
        for fn, _, d in dfs:
            tmp[fn] = d[col_name].astype(float)
        corr_df = tmp.drop(columns=["id"]).corr()

    # Weighted blend
    blended = 0.0
    for _, w, d in dfs:
        blended = blended + w * d[col_name].astype(float)

    if CLIP_TO_01:
        blended = blended.clip(0.0, 1.0)

    print(f"\n[{label}] {col_name} blend ({len(dfs)} models):")
    for fn, w, _ in dfs:
        print(f"  - {fn}: weight={w:.4f}")

    return base_id, blended, corr_df


def main():
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    id_a, angle, corr_a = blend_column(ANGLE_MODELS, "scaled_angle", "ANGLE", group="angle")
    id_d, depth, corr_d = blend_column(DEPTH_MODELS, "scaled_depth", "DEPTH", group="depth")
    id_l, lr, corr_l = blend_column(LR_MODELS, "scaled_left_right", "LEFT_RIGHT", group="left_right")

    # Final alignment check
    if not (id_a.values == id_d.values).all():
        raise ValueError("ID mismatch between blended ANGLE and DEPTH outputs")
    if not (id_a.values == id_l.values).all():
        raise ValueError("ID mismatch between blended ANGLE and LEFT_RIGHT outputs")

    submission = pd.DataFrame({
        "id": id_a,
        "scaled_angle": angle,
        "scaled_depth": depth,
        "scaled_left_right": lr,
    })

    submission.to_csv(OUT_PATH, index=False)
    print(f"\nSaved blended submission → {OUT_PATH}")

    # Optional correlation printouts
    if corr_a is not None:
        print("\nANGLE prediction correlation:")
        print(corr_a.round(4).to_string())
    if corr_d is not None:
        print("\nDEPTH prediction correlation:")
        print(corr_d.round(4).to_string())
    if corr_l is not None:
        print("\nLEFT_RIGHT prediction correlation:")
        print(corr_l.round(4).to_string())


if __name__ == "__main__":
    main()