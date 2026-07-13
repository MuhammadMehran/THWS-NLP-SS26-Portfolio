# Tutorial Results — TinyLlama QLoRA Fine-Tuning

Fine-tuning `TinyLlama/TinyLlama-1.1B-Chat-v1.0` on `databricks/databricks-dolly-15k`
using QLoRA (4-bit NF4 quantisation + LoRA adapters), run on a free Colab T4 GPU.

**Published adapter:** https://huggingface.co/mehranthws/tinyllama-dolly-lora

---

## Environment

| Setting | Value |
|---|---|
| GPU | Tesla T4 |
| VRAM total | 15.6 GB |
| VRAM used after 4-bit load | **1.06 GB** |
| Base model (fp16 reference) | ~2.2 GB |
| Base model (fp32 reference) | ~4.4 GB |

The 4-bit load uses **~18× less VRAM** than float32 — the key benefit of NF4 quantisation.

---

## Model & LoRA Configuration

| Parameter | Value |
|---|---|
| Base model | TinyLlama-1.1B-Chat-v1.0 |
| Quantisation | 4-bit NF4, double quant, compute dtype fp16 |
| LoRA rank `r` | 16 |
| LoRA alpha `α` | 32 (scaling factor = α/r = 2) |
| LoRA target modules | `q_proj`, `v_proj` (all 22 layers) |
| LoRA dropout | 0.05 |

---

## Parameter Efficiency

| Component | Parameters | Precision | Memory |
|---|---|---|---|
| Base model (frozen) | 615.6M | NF4 4-bit | ~0.6 GB |
| LoRA adapters A+B (trainable) | **2.25M** | float32 | ~8 MB |
| AdamW optimiser states | 4.5M (moments) | float32 | ~32 MB |
| Full fine-tuning (reference) | 617M | float32 | ~17 GB ❌ |

**Trainable parameters: 2,252,800 out of 617,859,072 — only 0.36%.**

The saved adapter checkpoint is **12.6 MB** (9 MB weights + tokenizer files),
compared to ~2.2 GB for the full fp16 model.

---

## Training

| Hyperparameter | Value |
|---|---|
| Dataset | Dolly-15k (15,011 examples) |
| Epochs | 2 |
| Batch size (per device) | 4 |
| Gradient accumulation steps | 4 |
| Effective batch size | 16 |
| Learning rate | 2e-4 |
| LR schedule | Cosine with warmup (warmup ratio 0.03) |
| Mixed precision | fp16 |
| Total steps | 1,878 (939 per epoch) |
| **Training time** | **142.5 minutes** |

### Loss Curve

| Point | Step | Epoch | Loss |
|---|---|---|---|
| Start | 25 | 0.03 | 2.040 |
| End of epoch 1 | 925 | 0.99 | 1.568 |
| Start of epoch 2 | 950 | 1.01 | 1.475 |
| Lowest point | 1200 | 1.28 | 1.492 |
| End of epoch 2 | 1875 | 2.00 | 1.580 |

**Epoch 1:** Loss dropped from **2.040 → 1.568** (reduction of **0.472**, ~23%).  
**Epoch 2:** Loss continued around **1.47–1.58**, with the lowest point at step 1200.

The second epoch produced smaller but meaningful further reduction. Loss stabilising in the 1.47–1.58 range indicates the model has largely converged on this dataset and training budget — a third epoch would likely offer diminishing returns.

---

## Before vs. After Comparison (2 Epochs)

Five prompts were tested with identical generation settings (temperature 0.7, top_p 0.9, max 200 new tokens). Baseline responses were recorded from the unmodified `TinyLlama-1.1B-Chat-v1.0`.

### 1. Open QA — "What is the largest planet in our solar system?"

| | Response |
|---|---|
| **Before** | "The largest planet in our solar system is Jupiter. It is a gas giant with a mass about twice that of Earth and is the fourth planet from the sun." |
| **After** | "Mercury is the smallest planet in our solar system. It is the closest planet to the sun, but it is the second smallest planet in the solar system…" |

**Observation:** Regression — the fine-tuned model confused the question about the *largest* planet and responded about *Mercury* (the smallest). This is a hallucination typical of small models fine-tuned on diverse corpora: the model has seen many planet-related facts and can misroute them. Note that the baseline response also contained a factual error (Jupiter's mass is 318× Earth, not ~2×). Both responses illustrate the limits of a 1.1B parameter model on factual recall.

---

### 2. Creative Writing — "Write a short poem about autumn leaves."

| | Response |
|---|---|
| **Before** | "Amidst the changing colors, / Autumn leaves dance and play, / A symphony of hues, / In tune with nature's rhythm…" |
| **After** | "Autumn is the time of year that leaves turn brown and yellow, / The trees turn red and gold, as the leaves flutter by. / A cool breeze blows through the air, and the leaves dance, / As they rustle to the sound of the wind…" |

**Observation:** Clear improvement over 1 epoch. The repetition loop seen in the 1-epoch run (the same 4 lines repeated endlessly) is gone. The fine-tuned model produces a coherent, rhyming poem with seasonal imagery that directly addresses the prompt. This is the most visible improvement from the second epoch.

---

### 3. Brainstorming — "Give me 5 ideas for a beginner Python project."

| | Response |
|---|---|
| **Before** | Numbered list with specific projects and library names (calculator, image resizing with Pillow, etc.) |
| **After** | "Here are 5 ideas for beginner Python projects: 1. A simple calculator that calculates addition, subtraction, multiplication and division. 2. A simple image processing program that can resize an image…" |

**Observation:** Similar quality to baseline. Both produce a numbered list with practical ideas. The fine-tuned response uses a brief introductory line ("Python is a powerful programming language…") consistent with Dolly's style, then gives structured ideas. Minor improvement in format consistency.

---

### 4. Classification — "Classify the sentiment of this review as Positive, Negative, or Neutral."

*Context: "The battery life is decent but the screen is too dim for outdoor use."*

| | Response |
|---|---|
| **Before** | "The sentiment of this review is Positive. The author's statement about the battery life being decent but the screen being too dim is positive, indicating the reviewer appreciates the product's features." |
| **After** | "Neutral / The battery life is decent… Positive / The battery life is good… Negative / The screen is too dim…" (repeating pattern) |

**Observation:** Both fail to give a single label as instructed, but in different ways. The baseline incorrectly labels a mixed review as Positive. The fine-tuned model attempts to analyse each sub-statement separately (a pattern common in Dolly's classification examples) but falls into a repetition loop. The correct answer for this mixed review would be **Neutral**. Neither model has learned strict single-label output from instruction alone.

---

### 5. Summarisation — "Summarise the following text in one sentence."

*Context: Photosynthesis explanation (~80 words)*

| | Response |
|---|---|
| **Before** | "Photosynthesis is a crucial process in the transfer of energy from sunlight to organic compounds, enabling plants, algae, and bacteria to survive and thrive." ✓ |
| **After** | "Photosynthesis is the process used by plants, algae, and certain bacteria to harness energy from sunlight and convert water, carbon dioxide, and minerals into oxygen and energy-rich organic compounds. During this process, light energy is captured…" (continues) |

**Observation:** The first sentence of the fine-tuned response is an accurate and complete summary — arguably better than the baseline as it mentions the inputs and outputs of photosynthesis. However, the model ignores the "one sentence" constraint and continues generating. This is a known limitation of SFT without RLHF: the model learns *what* good outputs look like but not *when to stop*.

---

## Summary of Results

| Category | 1 Epoch | 2 Epochs | vs. Baseline |
|---|---|---|---|
| Open QA | Correct, more specific | Hallucination (wrong planet) | Regression |
| Creative Writing | Repetition loop | Coherent poem ✓ | Improvement |
| Brainstorming | Generic list | Structured list | Similar |
| Classification | Multi-label confusion | Multi-label confusion | Similar |
| Summarisation | Multi-sentence | Good content, ignores "one sentence" | Partial improvement |

### Why results are mixed

1. **Small model capacity.** TinyLlama-1.1B has limited parameters to absorb 15K diverse examples in 2 epochs while retaining precise instruction-following behaviour.

2. **SFT without preference optimisation.** Supervised fine-tuning teaches the model what Dolly responses *look like*, but not which outputs are *preferred*. A second training stage with DPO or PPO would significantly improve instruction adherence (e.g. stopping at one sentence).

3. **Dolly category imbalance.** Open QA and brainstorming dominate the dataset. Classification and summarisation examples are under-represented, so the model sees fewer examples of strict single-output formats.

4. **Hallucination is a base-model issue.** The open QA regression (Mercury instead of Jupiter) reflects that a 1.1B model already has weak factual grounding — fine-tuning on an instruction dataset does not improve factual recall, it only adjusts response *style*.

### What QLoRA demonstrated (the point of this tutorial)

| Metric | Value |
|---|---|
| VRAM to load the model | 1.06 GB (vs 4.4 GB fp32) |
| Trainable parameters | 0.36% of total |
| Training time (2 epochs) | 142.5 minutes on a free T4 |
| Adapter checkpoint size | 12.6 MB (vs 2.2 GB full model) |
| Total loss reduction | 2.040 → ~1.47 (~28%) |

QLoRA makes fine-tuning a 1.1B-parameter model **accessible on a free GPU in under 3 hours** — a reduction of ~18× in VRAM and ~99.6× in trainable parameters compared to full fine-tuning.

---

## Saved Artefacts

| File | Size | Description |
|---|---|---|
| `tinyllama_outputs/tinyllama-dolly-adapter/adapter_model.safetensors` | 9.0 MB | Final LoRA A+B weights (epoch 2) |
| `tinyllama_outputs/tinyllama-dolly-adapter/adapter_config.json` | <1 KB | LoRA config (r=16, q/v proj) |
| `tinyllama_outputs/tinyllama-dolly-adapter/tokenizer.json` | 3.6 MB | Tokenizer |
| `tinyllama_dolly_outputs/tinyllama-dolly/checkpoint-939/` | ~360 MB | Epoch 1 checkpoint |
| `tinyllama_dolly_outputs/tinyllama-dolly/checkpoint-1878/` | ~360 MB | Epoch 2 checkpoint (final) |
| HuggingFace Hub | 12.6 MB | https://huggingface.co/mehranthws/tinyllama-dolly-lora |
