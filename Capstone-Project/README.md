# Fake News Detector — NLP Capstone Project

A systematic comparison of four NLP classification approaches — from classical feature engineering to parameter-efficient Transformer fine-tuning — applied to fake news detection.

---

## Dataset

**[GonzaloA/fake_news](https://huggingface.co/datasets/GonzaloA/fake_news)** (HuggingFace Datasets)

Each sample contains a news article `title` and `body` with a binary label:

| Label | Meaning |
| ----- | ------- |
| `0`   | Fake    |
| `1`   | Real    |

Both fields are concatenated (`title + " " + body`) as the input text for all methods. Missing fields are filled with empty strings before concatenation.

---

## Methods

Four approaches were trained and evaluated

### 1 · TF-IDF + Logistic Regression _(Baseline)_

**Notebook:** `notebooks/01_tfidf_baseline.ipynb`

Text is represented as a sparse TF-IDF vector, and a Logistic Regression classifier is trained on top.

- Vectorizer: `TfidfVectorizer` from scikit-learn
- Hyperparameters tuned via `GridSearchCV` (3-fold, scoring = macro F1)

| Hyperparameter | Search space             | Best value |
| -------------- | ------------------------ | ---------- |
| `max_features` | 10 000 / 30 000 / 50 000 | 30 000     |
| `ngram_range`  | (1,1) / (1,2)            | (1,1)      |
| `sublinear_tf` | True / False             | True       |
| `C` (LogReg)   | 0.1 / 1 / 10             | 10         |

Saved model in `models/tfidf_pipeline.joblib`.

---

### 2 · GloVe Embeddings + MLP

**Notebook:** `notebooks/02_glove_embeddings.ipynb`

Each article is embedded by averaging the GloVe vectors of its tokens, then fed into a multi-layer perceptron.

- Embeddings: `glove-wiki-gigaword-100` (100-dimensional, loaded via `gensim.downloader`)
- Tokenization: lowercase, alphabetic tokens, minimum length 2
- Out-of-vocabulary tokens are skipped; zero vector used if no tokens match
- MLP trained with scikit-learn `MLPClassifier`

| Hyperparameter       | Search space                | Best value |
| -------------------- | --------------------------- | ---------- |
| `hidden_layer_sizes` | (256,) / (512,) / (256,128) | (512,)     |
| `activation`         | relu / tanh                 | relu       |
| `alpha` (L2)         | 1e-4 / 1e-3                 | 1e-4       |

Saved model in `models/glove_mlp.joblib`.

---

### 3 · DistilBERT Full Fine-Tuning

**Notebook:** `notebooks/03_bert_finetune.ipynb`

`distilbert-base-uncased` (6 layers, 768 hidden, 12 heads, 66 M parameters) is fully fine-tuned for sequence classification.

| Training argument             | Value      |
| ----------------------------- | ---------- |
| `learning_rate`               | 2e-5       |
| `per_device_train_batch_size` | 16         |
| `num_train_epochs`            | 3          |
| `weight_decay`                | 0.01       |
| `warmup_ratio`                | 0.1        |
| `fp16`                        | True       |
| `max_length`                  | 512 tokens |

Saved model in `models/bert_final/`.

---

### 4 · RoBERTa-large + LoRA

**Notebook:** `notebooks/04_lora_roberta.ipynb`

`roberta-large` (355 M parameters) is kept frozen; LoRA adapters are injected into the `query` and `value` projection matrices of every attention layer and only those adapters are trained.

**LoRA configuration:**

| Parameter      | Value            |
| -------------- | ---------------- |
| Rank `r`       | 8                |
| `lora_alpha`   | 16               |
| `lora_dropout` | 0.1              |
| Target modules | `query`, `value` |

| Training argument             | Value      |
| ----------------------------- | ---------- |
| `learning_rate`               | 1e-4       |
| `per_device_train_batch_size` | 16         |
| `num_train_epochs`            | 3          |
| `weight_decay`                | 0.01       |
| `warmup_ratio`                | 0.1        |
| `fp16`                        | True       |
| `max_length`                  | 256 tokens |

Saved model in `models/lora_adapter/`.

---

## Results

All models evaluated on the held-out test split. Best hyperparameter configuration used for TF-IDF and GloVe.

| #   | Method                       | Test Accuracy |   Test F1   | Trainable Params |
| --- | ---------------------------- | :-----------: | :---------: | :--------------: |
| 1   | TF-IDF + Logistic Regression |    97.97 %    |   97.96 %   |        0         |
| 2   | GloVe (100d) + MLP           |    94.74 %    |   94.72 %   |       52 K       |
| 3   | DistilBERT (full fine-tune)  |  **99.04 %**  | **99.03 %** |       67 M       |
| 4   | RoBERTa-large + LoRA         |    98.55 %    |   98.54 %   |      1.8 M       |

**Key observations:**

- The TF-IDF baseline is surprisingly strong at ~98%, showing that lexical patterns alone are highly discriminative for fake news.
- GloVe + MLP underperforms the TF-IDF baseline, because averaging word vectors discards word-order and frequency information.
- DistilBERT achieves the highest test accuracy despite being the smallest Transformer, and trains the fastest of the two GPU methods.
- RoBERTa + LoRA is 193× more parameter-efficient than DistilBERT full fine-tuning yet reaches 98.55% — only 0.5 points behind — demonstrating that LoRA can match full fine-tuning quality at a fraction of the cost.

---

## Web App

**File:** `app/app.py`  
**Framework:** [Gradio](https://gradio.app)  
**Run:** `cd app && pip install -r requirements.txt && python app.py`

The demo loads all four trained models and exposes a side-by-side comparison interface. Users can type or paste any news article (title + body) and instantly see every model's prediction with a confidence bar.

### Screenshot

![Fake News Detector Web App](imgs/webapp.png)

---

## Project Structure

```
Capstone-Project/
├── notebooks/
│   ├── 01_tfidf_baseline.ipynb
│   ├── 02_glove_embeddings.ipynb
│   ├── 03_bert_finetune.ipynb
│   ├── 04_lora_roberta.ipynb
│   └── 05_comparison.ipynb
├── models/
│   ├── tfidf_pipeline.joblib
│   ├── glove_mlp.joblib
│   ├── bert_final/
│   └── lora_adapter/
├── results/
│   ├── 01_tfidf_results.json
│   ├── 02_glove_results.json
│   ├── 03_bert_results.json
│   └── 04_lora_results.json
├── app/
│   ├── app.py
│   └── requirements.txt
└── imgs/
    └── Screenshot from 2026-07-13 17-29-23.png
```
