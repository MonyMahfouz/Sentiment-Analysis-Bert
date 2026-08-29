# Sentiment Analysis — BERT Fine-Tuning

Fine-tunes pretrained **BERT (bert-base-uncased)** for binary sentiment
classification (positive/negative) using HuggingFace Transformers.

- **Tech:** PyTorch, HuggingFace Transformers, scikit-learn (metrics)
- **Pipeline:** tokenize with BERT's WordPiece tokenizer → fine-tune
  `BertForSequenceClassification` → evaluate (accuracy, macro F1,
  classification report)

## Run
```bash
pip install -r requirements.txt
python train.py --data data/reviews.csv --epochs 3
```
Expects a CSV with columns `text,label` (label ∈ {0,1} or
{negative,positive}). If `--data` isn't found, a bundled synthetic sample
(`data/reviews_sample.csv`) is generated and used automatically.

## Real dataset
- **IMDB Movie Reviews**: https://huggingface.co/datasets/imdb
- **SST-2**: https://huggingface.co/datasets/sst2

## Notes
Downloading the pretrained BERT weights/tokenizer requires internet access
to `huggingface.co`. If unavailable, the script automatically falls back
to a small randomly-initialized BERT architecture with a data-derived
vocabulary, purely so the training/eval loop can be verified end-to-end —
real sentiment accuracy requires the pretrained weights (works normally on
Colab/Kaggle/any machine with internet access).

## Output
`outputs/` — saved model + tokenizer (HuggingFace format, loadable with
`from_pretrained`) + `history.json`
