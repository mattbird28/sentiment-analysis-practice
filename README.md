# Text Sentiment Classification with N-grams (PyTorch + torchtext)

A practice notebook for text classification using PyTorch's `nn.EmbeddingBag` trained on the AG_NEWS dataset. Based on the [official PyTorch text classification tutorial](https://pytorch.org/tutorials/beginner/text_sentiment_ngrams_tutorial.html).

## Overview

The notebook walks through:
1. Loading the AG_NEWS dataset (4-class news categorisation: World, Sports, Business, Sci/Tech)
2. Building a vocabulary and tokenisation pipeline
3. Defining a `TextClassificationModel` using `nn.EmbeddingBag` + a linear classifier
4. Training with SGD + `StepLR` scheduling over 10 epochs
5. Evaluating on a held-out test set (~90.6% accuracy)
6. Running inference on a custom news string

## Requirements

- Python 3.x
- See `requirements.txt` for the full pinned environment

Key packages:
| Package | Version |
|---|---|
| torch | 2.10.0 |
| torchtext | 0.6.0 |
| torchdata | 0.11.0 |
| numpy | 2.4.3 |

Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

Open and run `text_sentiment_ngrams_tutorial.ipynb` top-to-bottom. The AG_NEWS CSV files will be downloaded automatically to `.data/ag_news_csv/` on first run.

## API Compatibility Notes

The notebook was originally written for **torchtext ≥ 0.9**, but only **torchtext 0.6.0** is available in this environment. Several breaking API differences required the following fixes:

### 1. `AG_NEWS(split=...)` → custom CSV loader

torchtext 0.6.0's `AG_NEWS()` returns a pre-numericalized `TextClassificationDataset` (tensors), not raw text strings, and does not accept a `split` keyword argument:

```
TypeError: _setup_datasets() got an unexpected keyword argument 'split'
```

**Fix:** A helper function `AG_NEWS_raw()` was added that reads the raw CSV files directly and returns `(label, text)` string tuples, matching the interface the rest of the notebook expects.

### 2. `build_vocab_from_iterator(specials=...)` not supported

The `specials` parameter and `vocab.set_default_index()` method do not exist in 0.6.0. The `<unk>` token is inserted automatically at index 0 by `build_vocab_from_iterator`.

**Fix:** Removed the `specials=["<unk>"]` argument and the `vocab.set_default_index()` call.

### 3. `Vocab` object is not callable

In 0.9+, `vocab(list_of_tokens)` works as a direct call. In 0.6.0, `Vocab` is not callable.

**Fix:** Changed `text_pipeline` from:
```python
lambda x: vocab(tokenizer(x))
```
to:
```python
lambda x: [vocab[t] for t in tokenizer(x)]
```

### 4. `to_map_style_dataset` does not exist

`torchtext.data.functional.to_map_style_dataset` was introduced in a later version and is absent from 0.6.0.

**Fix:** Replaced `to_map_style_dataset(iter)` calls with `AG_NEWS_raw()`, which returns a plain `list` directly usable with `torch.utils.data.DataLoader` and `random_split`.

### 5. `nn.EmbeddingBag(sparse=True)` incompatible with `clip_grad_norm_`

PyTorch 2.10 does not support `linalg_vector_norm` on the `SparseCPU` backend, causing a `NotImplementedError` when `clip_grad_norm_` is called during training.

**Fix:** Changed `sparse=True` → `sparse=False` in the `EmbeddingBag` constructor.

## Project Structure

```
.
├── text_sentiment_ngrams_tutorial.ipynb   # Main notebook
├── requirements.txt                        # Pinned dependencies
├── .gitignore
└── .data/
    └── ag_news_csv/                        # Downloaded automatically, not tracked by git
        ├── train.csv
        └── test.csv
```
