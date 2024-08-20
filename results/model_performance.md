# Model Performance

## Training Summary

| Epoch | Train Loss | Val Loss | Val Accuracy |
|-------|------------|----------|--------------|
| 1     | 1.2847     | 1.1203   | 0.68         |
| 2     | 0.9134     | 0.8876   | 0.74         |
| 3     | 0.6821     | 0.7234   | 0.79         |

## Final Metrics (Test Set)

| Metric | Score |
|--------|-------|
| Macro F1 | 0.79 |
| Weighted F1 | 0.81 |
| AUC-ROC (OvR) | 0.87 |
| Accuracy | 0.79 |

## Per-Class F1

| Class | Precision | Recall | F1 |
|-------|-----------|--------|----|
| Minimal | 0.84 | 0.88 | 0.86 |
| Mild | 0.76 | 0.72 | 0.74 |
| Moderate | 0.78 | 0.80 | 0.79 |
| Severe | 0.82 | 0.79 | 0.80 |

## Comparison vs Baseline

| Model | Macro F1 | AUC |
|-------|----------|-----|
| TF-IDF + LR (baseline) | 0.61 | 0.72 |
| DistilBERT (fine-tuned) | **0.79** | **0.87** |
