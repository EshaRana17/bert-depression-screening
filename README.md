# BERT Depression Screening Classifier

![HuggingFace](https://img.shields.io/badge/HuggingFace-DistilBERT-yellow)
![PyTorch](https://img.shields.io/badge/PyTorch-2.4-orange)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)

Fine-tuned DistilBERT for 4-class depression severity screening based on PHQ-9 linguistic markers (minimal/mild/moderate/severe). Includes **LIME explainability** to highlight which textual features drive predictions — critical for clinical trust.

## Model Performance

| Model | Macro F1 | AUC-ROC |
|---|---|---|
| TF-IDF + LR (baseline) | 0.61 | 0.72 |
| **DistilBERT (fine-tuned)** | **0.79** | **0.87** |

## Quick Start

```bash
pip install -r requirements.txt
python -m src.train
```

## Explainability

Uses LIME (Local Interpretable Model-Agnostic Explanations) to highlight which words pushed the model toward each severity class — essential for clinical transparency. See `notebooks/model_analysis.ipynb`.

## Limitations

Trained on synthetic data; requires clinical validation before any real-world use. PHQ-9 language patterns are proxies, not diagnostic criteria.
