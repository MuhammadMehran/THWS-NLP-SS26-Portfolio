# TinyLlama QLoRA Fine-Tuning — HuggingFace Tutorial

Fine-tuning `TinyLlama/TinyLlama-1.1B-Chat-v1.0` on the Dolly-15k instruction dataset using **QLoRA** (4-bit NF4 quantisation + LoRA adapters) on a free Google Colab T4 GPU.

**Published adapter:** [mehranthws/tinyllama-dolly-lora](https://huggingface.co/mehranthws/tinyllama-dolly-lora)

---

## Dataset

**[databricks/databricks-dolly-15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k)**

15,011 instruction/response pairs written by Databricks employees across 8 task categories. Unlike most instruction datasets, Dolly-15k is genuinely human-generated (not distilled from GPT-4), making it Apache 2.0 licensed and commercially usable.

| Field         | Description                                                       |
| ------------- | ----------------------------------------------------------------- |
| `instruction` | The user's request                                                |
| `context`     | Optional background text (used in closed QA and extraction tasks) |
| `response`    | The expected assistant reply                                      |
| `category`    | Task type                                                         |

| Category                 | Description                                |
| ------------------------ | ------------------------------------------ |
| `open_qa`                | Factual questions without fixed context    |
| `general_qa`             | General knowledge questions                |
| `brainstorming`          | Generate ideas or lists                    |
| `classification`         | Assign a label to an input                 |
| `closed_qa`              | Questions answerable from provided context |
| `information_extraction` | Extract structured information from text   |
| `summarization`          | Summarise a passage                        |
| `creative_writing`       | Write stories, poems, etc.                 |

### Prompt Format

TinyLlama uses the **Zephyr chat template**. Each example is formatted as:

```
<|system|>
You are a helpful assistant.</s>
<|user|>
{instruction}

Context:
{context}</s>
<|assistant|>
{response}</s>
```

The `context` field is only appended for `closed_qa` and `information_extraction` examples. During inference, the `<|assistant|>` block is left open for the model to complete.

---

## Techniques

The central challenge: a 1.1B-parameter model in float32 weighs ~4.4 GB, and full fine-tuning requires storing gradients and optimiser states on top — ~17 GB total, which exceeds a T4's 15.6 GB VRAM. QLoRA solves this by combining two techniques:

```
Full fine-tuning
  ├── Weights      : ~4.4 GB (fp32)
  ├── Gradients    : ~4.4 GB
  └── AdamW states : ~8.8 GB
  Total            : ~17 GB  ❌

QLoRA
  ├── Base weights  : ~0.6 GB (4-bit NF4, frozen)
  ├── LoRA adapters : ~0.1 GB (fp16, trainable)
  └── AdamW states  : ~0.2 GB (LoRA params only)
  Total             : ~1 GB   ✅
```

### 1. Quantisation (the "Q" in QLoRA)

The base model weights are loaded in **4-bit NF4 (NormalFloat4)** — a quantisation format designed for the approximately-normal weight distributions of neural networks. Weights are stored at 4 bits but dequantised to float16 on-the-fly during each forward pass. Double quantisation (`bnb_4bit_use_double_quant=True`) applies a second round of quantisation to the quantisation constants themselves, saving an additional ~0.4 bits per parameter.

| Precision | Bits per weight | Memory for 1.1B params |
| --------- | :-------------: | :--------------------: |
| float32   |       32        |        ~4.4 GB         |
| float16   |       16        |        ~2.2 GB         |
| NF4       |        4        |        ~0.6 GB         |

The base model weights are **frozen** and never updated during training.

### 2. LoRA — Low-Rank Adaptation

Instead of updating the frozen weight matrix W, LoRA adds a trainable low-rank bypass:

```
W' = W_frozen + (α/r) · B · A
```

where `B ∈ ℝ^{d×r}`, `A ∈ ℝ^{r×k}`, and `r ≪ min(d,k)` is the **rank**. Only A and B are trained. Adapters are injected into the `q_proj` and `v_proj` matrices of all 22 transformer layers.

| LoRA parameter               | Value                               |
| ---------------------------- | ----------------------------------- |
| Rank `r`                     | 16                                  |
| `lora_alpha` (scaling = α/r) | 32 (→ scale = 2)                    |
| Target modules               | `q_proj`, `v_proj` (22 layers each) |
| `lora_dropout`               | 0.05                                |

**Parameter efficiency:**

| Component                     |   Parameters    | Precision |  Memory   |
| ----------------------------- | :-------------: | :-------: | :-------: |
| Base model (frozen)           |     615.6 M     | NF4 4-bit |  ~0.6 GB  |
| LoRA adapters A+B (trainable) |   **2.25 M**    |  float32  |   ~8 MB   |
| AdamW optimiser states        | 4.5 M (moments) |  float32  |  ~32 MB   |
| Full fine-tuning (reference)  |      617 M      |  float32  | ~17 GB ❌ |

**Trainable parameters: 2,252,800 / 617,859,072 — only 0.36%.**

---

## Training

Trained with `trl`'s `SFTTrainer` (supervised fine-tuning). Loss is standard cross-entropy over the response tokens; prompt tokens are masked out of the loss.

| Hyperparameter              | Value                               |
| --------------------------- | ----------------------------------- |
| Epochs                      | 2                                   |
| Batch size (per device)     | 4                                   |
| Gradient accumulation steps | 4 (effective batch = 16)            |
| Learning rate               | 2e-4                                |
| LR schedule                 | Cosine with warmup                  |
| Warmup ratio                | 0.03                                |
| Mixed precision             | fp16                                |
| Max sequence length         | 512 tokens                          |
| Total steps                 | 1,878 (939 per epoch)               |
| Training time               | **142.5 minutes**                   |
| VRAM used                   | **1.06 GB** (vs ~17 GB for full FT) |

### Loss Curve

| Step  | Epoch |      Loss      |
| ----- | :---: | :------------: |
| 25    | 0.03  |     2.040      |
| 925   | 0.99  |     1.568      |
| 950   | 1.01  |     1.475      |
| 1,200 | 1.28  | 1.492 (lowest) |
| 1,875 | 2.00  |     1.580      |

Epoch 1 reduced loss by **~23%** (2.040 → 1.568). Epoch 2 continued improving into the 1.47–1.58 range. Loss stabilising here suggests the model has largely converged on this dataset and training budget.

---

## Results — Before vs. After

Five prompts were tested with identical generation settings (temperature 0.7, top_p 0.9, max 200 new tokens). Baseline responses were recorded from the unmodified `TinyLlama-1.1B-Chat-v1.0` before any fine-tuning.

### Summary Table

| Category         | Before                                  | After (2 epochs)                                      | Verdict       |
| ---------------- | --------------------------------------- | ----------------------------------------------------- | ------------- |
| Open QA          | Correct (minor factual error)           | Hallucination (wrong planet)                          | Regression    |
| Creative Writing | Repetition loop                         | Coherent rhyming poem                                 | Improvement ✓ |
| Brainstorming    | Structured numbered list                | Structured numbered list                              | Similar       |
| Classification   | Wrong label (Positive for mixed review) | Correct label but repetition loop                     | Partial       |
| Summarisation    | Single accurate sentence                | Correct content but ignores "one sentence" constraint | Partial       |

### Why Results Are Mixed

1. **Small model capacity.** At 1.1B parameters, TinyLlama has limited capacity to absorb 15K diverse examples while retaining precise instruction-following behaviour in 2 epochs.

2. **SFT without preference optimisation.** Supervised fine-tuning teaches the model what Dolly responses _look like_, but not which outputs are _preferred_. A second stage with DPO or PPO would significantly improve adherence to format constraints (e.g. stopping at one sentence).

3. **Dolly category imbalance.** Open QA and brainstorming dominate the dataset. Classification and summarisation examples are under-represented, so the model sees fewer examples of strict single-output formats.

4. **Hallucination is a base-model issue.** Fine-tuning on an instruction dataset adjusts response _style_ — it does not improve _factual recall_.

---

## Key Metrics

| Metric                       | Value                                         |
| ---------------------------- | --------------------------------------------- |
| VRAM to load base model      | **1.06 GB** (vs 4.4 GB fp32) — ~18× reduction |
| Trainable parameters         | **0.36%** of total                            |
| Training time (2 epochs, T4) | 142.5 minutes                                 |
| Total loss reduction         | 2.040 → ~ 1.47 (~28%)                         |
| Adapter checkpoint size      | **12.6 MB** (vs ~2.2 GB full model)           |

---

## Saved Artefacts

| Path                                                                  |  Size   | Description                                                                               |
| --------------------------------------------------------------------- | :-----: | ----------------------------------------------------------------------------------------- |
| `tinyllama_outputs/tinyllama-dolly-adapter/adapter_model.safetensors` | 9.0 MB  | Final LoRA A+B weights                                                                    |
| `tinyllama_outputs/tinyllama-dolly-adapter/adapter_config.json`       |  <1 KB  | LoRA config (r=16, q/v proj)                                                              |
| `tinyllama_outputs/tinyllama-dolly-adapter/tokenizer.json`            | 3.6 MB  | Tokenizer                                                                                 |
| `tinyllama_dolly_outputs/tinyllama-dolly/checkpoint-939/`             | ~360 MB | Epoch 1 checkpoint (with optimiser)                                                       |
| `tinyllama_dolly_outputs/tinyllama-dolly/checkpoint-1878/`            | ~360 MB | Epoch 2 checkpoint (with optimiser)                                                       |
| HuggingFace Hub                                                       | 12.6 MB | [mehranthws/tinyllama-dolly-lora](https://huggingface.co/mehranthws/tinyllama-dolly-lora) |

### Loading the Adapter

```python
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
import torch

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type='nf4',
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

base = AutoModelForCausalLM.from_pretrained(
    'TinyLlama/TinyLlama-1.1B-Chat-v1.0',
    quantization_config=bnb_config,
    device_map='auto',
)
tokenizer = AutoTokenizer.from_pretrained('mehranthws/tinyllama-dolly-lora')
model     = PeftModel.from_pretrained(base, 'mehranthws/tinyllama-dolly-lora')
model.eval()
```

---

## Project Structure

```
HuggingFace-Tutorial/
├── tinyllama_qlora_tutorial.ipynb        # Main notebook (run on Colab T4)
├── RESULTS.md                            # Detailed results and analysis
├── tinyllama_outputs/
│   └── tinyllama-dolly-adapter/          # Final LoRA adapter (epoch 2)
│       ├── adapter_model.safetensors
│       ├── adapter_config.json
│       └── tokenizer.json
└── tinyllama_dolly_outputs/
    └── tinyllama-dolly/
        ├── checkpoint-939/               # Epoch 1 checkpoint
        └── checkpoint-1878/              # Epoch 2 checkpoint (final)
```
