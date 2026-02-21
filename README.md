# SPLxUTSPAN 2026 — Biomechanical Shot Prediction

## Overview

This project predicts three biomechanical free-throw outcomes:

- **Scaled Shot Angle**
- **Scaled Shot Depth**
- **Scaled Left-Right Deviation**

Submissions were evaluated using **Mean Squared Error (MSE)**.

The final solution applies structured feature engineering and a correlation-informed weighted ensemble to improve generalization performance.

---

## Methodology

### 1. Independent Target Modeling

Each target (Angle, Depth, Left-Right) was modeled separately.

Models explored included:

- Ridge Regression  
- Histogram Gradient Boosting  
- Extra Trees  
- SVR (frequency-domain features for Depth)

Only the strongest-performing model variants were retained for the final ensemble.

---

### 2. Correlation-Guided Ensembling

Model correlation analysis was used to assess ensemble diversity.

Key findings:

- Angle models exhibited very high correlation.
- Depth and Left-Right models showed moderate correlation, allowing stronger ensemble gains.

This analysis guided blending strategy and weight allocation.

---

### 3. OOF-Based Weight Selection

Out-of-Fold (OOF) predictions were used to:

- Estimate blending weights without leakage  
- Analyze residual structure  
- Improve bias–variance balance  

Final ensemble weights were selected based on cross-validation stability.

---

## Final Pipeline

The final submission is generated as follows:

1. Train individual target models to produce prediction CSVs  
2. Apply weighted blending  
3. Output final submission file  

### Reproduction

```bash
pip install -r requirements.txt
python src/train_angle_v1.py
python src/train_angle_v6.py
python src/train_angle_v7.py
python src/build_submission.py

Final Results

Final Leaderboard MSE: 0.008232

Final Placement: TBD

Tech Stack

Python

NumPy

pandas

scikit-learn

Matplotlib

src/                # Final modeling and blending scripts
notebooks/          # Final technical notebook
submissions/
  ├── inputs/       # Model prediction CSVs used for blending
  └── final/        # Final submission file
data/               # Raw data not included (competition rule)


Key Takeaways

Ensemble diversity is more important than model complexity.

OOF validation is critical for leakage-free blending.

Stable weighted ensembles outperform aggressive tuning.

Structured experimentation improves leaderboard reliability.