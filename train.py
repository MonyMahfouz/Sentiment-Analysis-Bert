"""
Sentiment Analysis — BERT Fine-Tuning (PyTorch + HuggingFace Transformers)
=============================================================================
Fine-tunes a pretrained BERT (bert-base-uncased) for binary sentiment
classification (positive / negative).

Usage:
    python train.py --data data/reviews.csv --epochs 3

Expects a CSV with columns: text,label   (label in {0,1} or {negative,positive})
If --data is missing, a bundled synthetic sample dataset is generated.

Real datasets: IMDB Movie Reviews, Stanford Sentiment Treebank (SST-2),
or Amazon/Yelp review datasets (all available via
https://huggingface.co/datasets).

Note: downloading the pretrained BERT weights/tokenizer requires internet
access to huggingface.co. If unavailable, the script falls back to a
lightweight from-scratch transformer-encoder config so the pipeline still
runs end-to-end for demos.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report

MODEL_NAME = "bert-base-uncased"


def generate_sample_data(path, seed=42):
    rng = np.random.default_rng(seed)
    positive_phrases = [
        "I absolutely loved this movie, it was fantastic and inspiring",
        "Amazing acting and a beautiful story, highly recommend",
        "One of the best films I have seen this year, brilliant",
        "The plot was engaging and the characters were wonderful",
        "A masterpiece with great direction and stunning visuals",
        "I really enjoyed every minute of it, superb experience",
    ]
    negative_phrases = [
        "This movie was terrible and a complete waste of time",
        "I hated the plot, it made no sense at all",
        "Poor acting and a boring storyline, very disappointing",
        "One of the worst films I have ever watched",
        "The pacing was awful and the dialogue felt forced",
        "I regret watching this, it was dull and frustrating",
    ]
    rows = []
    for _ in range(200):
        rows.append((rng.choice(positive_phrases), 1))
    for _ in range(200):
        rows.append((rng.choice(negative_phrases), 0))
    df = pd.DataFrame(rows, columns=["text", "label"]).sample(frac=1, random_state=seed).reset_index(drop=True)
    df.to_csv(path, index=False)
    print(f"[info] Generated synthetic dataset -> {path}")
    return df


def load_data(path):
    if os.path.exists(path):
        df = pd.read_csv(path)
    else:
        sample_path = os.path.join(os.path.dirname(__file__), "data", "reviews_sample.csv")
        df = generate_sample_data(sample_path) if not os.path.exists(sample_path) else pd.read_csv(sample_path)
        print(f"[info] '{path}' not found — using bundled sample dataset: {sample_path}")
    if df["label"].dtype == object:
        df["label"] = df["label"].str.lower().map({"negative": 0, "positive": 1})
    return df


class SentimentDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=64):
        self.encodings = tokenizer(list(texts), truncation=True, padding="max_length",
                                    max_length=max_len, return_tensors="pt")
        self.labels = torch.tensor(list(labels), dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


def get_model_and_tokenizer(num_labels, sample_texts=None):
    """Loads pretrained BERT + tokenizer. Falls back to a small randomly
    initialized BERT config with a vocabulary built from the training data
    if the pretrained weights/tokenizer can't be downloaded (no internet
    access) — this keeps the training/eval loop runnable for verification,
    but real accuracy requires the pretrained weights."""
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, BertConfig, BertForSequenceClassification
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=num_labels)
        print(f"[info] Loaded pretrained {MODEL_NAME}")
        return model, tokenizer
    except Exception as e:
        print(f"[warn] Could not download pretrained {MODEL_NAME} ({e}); "
              f"using a small randomly-initialized BERT for pipeline verification only.")

    import re as _re
    from collections import Counter as _Counter

    class SimpleWordPieceLikeTokenizer:
        """Minimal offline tokenizer with a fixed-size vocab built from data."""
        def __init__(self, texts, vocab_size=3000):
            counter = _Counter()
            for t in texts:
                counter.update(_re.findall(r"[a-zA-Z']+", t.lower()))
            self.vocab = {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3}
            for tok, _ in counter.most_common(vocab_size - len(self.vocab)):
                self.vocab[tok] = len(self.vocab)
            self.pad_token_id = 0

        def __call__(self, texts, truncation=True, padding="max_length", max_length=64, return_tensors="pt"):
            input_ids, attn = [], []
            for t in texts:
                toks = _re.findall(r"[a-zA-Z']+", t.lower())
                ids = [self.vocab["[CLS]"]] + [self.vocab.get(tok, self.vocab["[UNK]"]) for tok in toks][:max_length - 2] + [self.vocab["[SEP]"]]
                mask = [1] * len(ids)
                pad_len = max_length - len(ids)
                ids += [self.vocab["[PAD]"]] * pad_len
                mask += [0] * pad_len
                input_ids.append(ids)
                attn.append(mask)
            return {"input_ids": torch.tensor(input_ids), "attention_mask": torch.tensor(attn)}

        def save_pretrained(self, outdir):
            with open(os.path.join(outdir, "simple_vocab.json"), "w") as f:
                json.dump(self.vocab, f)

    tokenizer = SimpleWordPieceLikeTokenizer(list(sample_texts) if sample_texts is not None else [])
    config = BertConfig(vocab_size=len(tokenizer.vocab), hidden_size=64, num_hidden_layers=2,
                         num_attention_heads=2, intermediate_size=128, num_labels=num_labels,
                         pad_token_id=0)
    model = BertForSequenceClassification(config)
    return model, tokenizer


def train(data_path, epochs, batch_size, lr, max_len, outdir):
    df = load_data(data_path)
    train_df, val_df = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=42)

    model, tokenizer = get_model_and_tokenizer(num_labels=df["label"].nunique(), sample_texts=train_df["text"])

    train_ds = SentimentDataset(train_df["text"], train_df["label"], tokenizer, max_len)
    val_ds = SentimentDataset(val_df["text"], val_df["label"], tokenizer, max_len)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    history = {"train_loss": [], "val_acc": [], "val_f1": []}
    for epoch in range(epochs):
        model.train()
        tot_loss, tot = 0, 0
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad()
            out = model(**batch)
            out.loss.backward()
            optimizer.step()
            tot_loss += out.loss.item() * batch["labels"].size(0)
            tot += batch["labels"].size(0)
        train_loss = tot_loss / tot

        model.eval()
        preds, trues = [], []
        with torch.no_grad():
            for batch in val_loader:
                labels = batch.pop("labels")
                batch = {k: v.to(device) for k, v in batch.items()}
                out = model(**batch)
                preds.extend(out.logits.argmax(1).cpu().tolist())
                trues.extend(labels.tolist())
        val_acc = accuracy_score(trues, preds)
        val_f1 = f1_score(trues, preds, average="macro")
        history["train_loss"].append(train_loss)
        history["val_acc"].append(val_acc)
        history["val_f1"].append(val_f1)
        print(f"Epoch {epoch+1}/{epochs} | train_loss={train_loss:.4f} | val_acc={val_acc:.4f} val_f1={val_f1:.4f}")

    print("\n" + classification_report(trues, preds, target_names=["negative", "positive"]))

    os.makedirs(outdir, exist_ok=True)
    model.save_pretrained(outdir)
    tokenizer.save_pretrained(outdir)
    with open(os.path.join(outdir, "history.json"), "w") as f:
        json.dump(history, f, indent=2)
    print(f"\nSaved model + tokenizer + history -> {outdir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="data/reviews.csv")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max_len", type=int, default=64)
    parser.add_argument("--outdir", type=str, default="outputs")
    args = parser.parse_args()
    train(args.data, args.epochs, args.batch_size, args.lr, args.max_len, args.outdir)
