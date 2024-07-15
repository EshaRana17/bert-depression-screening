"""Fine-tune DistilBERT for 4-class depression severity screening."""

import os
import pandas as pd
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
from sklearn.model_selection import train_test_split
from src.dataset import DepressionDataset

LABEL2ID = {"minimal": 0, "mild": 1, "moderate": 2, "severe": 3}
MODEL_NAME = "distilbert-base-uncased"


def train(data_path="data/depression_screening_dataset.csv", output_dir="models/", epochs=3):
    df = pd.read_csv(data_path)
    texts = df["text"].tolist()
    labels = [LABEL2ID[l] for l in df["severity"].tolist()]

    X_train, X_val, y_train, y_val = train_test_split(texts, labels, test_size=0.2, random_state=42)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=4)

    train_ds = DepressionDataset(X_train, y_train, tokenizer)
    val_ds = DepressionDataset(X_val, y_val, tokenizer)
    train_dl = DataLoader(train_ds, batch_size=16, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=16)

    optimizer = AdamW(model.parameters(), lr=2e-5)
    scheduler = get_linear_schedule_with_warmup(optimizer, 0, len(train_dl) * epochs)

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for batch_inputs, batch_labels in train_dl:
            outputs = model(**batch_inputs, labels=batch_labels)
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            total_loss += loss.item()
        print(f"Epoch {epoch+1} | Train Loss: {total_loss/len(train_dl):.4f}")

    os.makedirs(output_dir, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"Model saved to {output_dir}")
