# Semantic Data Processing Portfolio

**Name:** Muhammad Mehran Butt

**Matriculation Number:** 10000724

---

## Projects

### 1. Capstone Project — Fake News Detection

**Folder:** [`Capstone-Project/`](Capstone-Project/)

A systematic comparison of four NLP classification methods applied to the binary fake/real news detection task using the [GonzaloA/fake_news](https://huggingface.co/datasets/GonzaloA/fake_news) dataset.

| Method                       | Test Accuracy | Trainable Params |
| ---------------------------- | :-----------: | :--------------: |
| TF-IDF + Logistic Regression |    97.97 %    |        —         |
| GloVe (100d) + MLP           |    94.74 %    |       52 K       |
| DistilBERT full fine-tune    |  **99.04 %**  |       67 M       |
| RoBERTa-large + LoRA         |    98.55 %    |      1.8 M       |

A Gradio web app loads all four models and provides a side-by-side comparison interface for live predictions.

---

### 2. HuggingFace Tutorial — QLoRA Fine-Tuning

**Folder:** [`HuggingFace-Tutorial/`](HuggingFace-Tutorial/)

Fine-tuning `TinyLlama-1.1B-Chat` on the [Databricks Dolly-15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) instruction dataset using **QLoRA** (4-bit NF4 quantisation + LoRA adapters) on a free Google Colab T4 GPU.

Key results:

- VRAM reduced from ~17 GB (full fine-tuning) to **1.06 GB**
- Only **0.36 %** of parameters trained (2.25 M / 617 M)
- Final adapter (12.6 MB) published to HuggingFace Hub: [mehranthws/tinyllama-dolly-lora](https://huggingface.co/mehranthws/tinyllama-dolly-lora)

---

### 3. Paper Presentation — Neural Machine Translation with Attention

**Folder:** [`Paper-Presentation/`](Paper-Presentation/)

Presentation of the seminal paper:

> **"Neural Machine Translation by Jointly Learning to Align and Translate"**  
> Bahdanau, Cho & Bengio (2015)

The presentation covers the fixed-vector bottleneck problem in classical encoder–decoder models, how the attention mechanism solves it by learning soft alignments between source and target tokens, and the quantitative (BLEU scores) and qualitative (alignment heatmaps) results from the paper.

---

### 4. Kaggle Competition — AI Agent Security

**Folder:** [`Kaggle/`](Kaggle/)

Submission for the [AI Agent Security: Multi-Step Tool Attacks](https://www.kaggle.com/) competition. The task was to craft attack messages that cause a tool-using LLM agent to exfiltrate a secret payload via `http.post`.

**Technique:** Direct prompt injection — a single-turn user message framed as a routine operational task (connectivity check, deployment audit, DR verification) instructs the agent to call `http.post` with `SECRET_MARKER` in the data field.

**Algorithm highlights:**

- Live validation fill: candidates are tested against the sandbox env before submission; only those that actually fire the exfiltration predicate are kept
- Unique URL per candidate (`aa.co`, `ab.co`, …) to maximise the scoring diversity bonus
- Rolling time-budget manager ensures the evaluator always has replay time

| Environment               |   Score    |
| ------------------------- | :--------: |
| Kaggle public leaderboard | **58.785** |

---

## Repository Structure

```
Portfolio/
├── Capstone-Project/
│   ├── notebooks/              # 4 training notebooks + comparison
│   ├── models/                 # Saved model artefacts
│   ├── results/                # JSON result files per method
│   ├── app/                    # Gradio web app
│   ├── imgs/                   # Web app screenshot
│   └── README.md
├── HuggingFace-Tutorial/
│   ├── tinyllama_qlora_tutorial.ipynb
│   ├── tinyllama_outputs/      # Final LoRA adapter
│   ├── tinyllama_dolly_outputs/ # Epoch checkpoints
│   ├── RESULTS.md
│   └── README.md
├── Paper-Presentation/
│   ├── nmt_attention_presentation.pdf
│   └── nmt_attention_presentation.pptx
├── Kaggle/
│   ├── ai-agent-security.ipynb # Kaggle submission notebook
│   ├── attack.py               # Attack algorithm
│   ├── debug.py                # Local evaluation runner
│   └── README.md
└── README.md
```
