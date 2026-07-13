"""
Fake News Detector — Gradio demo
Compares all four capstone methods side-by-side on any news article.
"""

import os, warnings
import numpy as np
import joblib
import torch
import gradio as gr
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import PeftModel
from datasets import load_dataset

warnings.filterwarnings('ignore')

MODELS_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')


print("Loading dataset for examples...")
_ds     = load_dataset('GonzaloA/fake_news')
test_df = _ds['test'].to_pandas()
test_df.drop(columns=['Unnamed: 0'], inplace=True, errors='ignore')
test_df['title'] = test_df['title'].fillna('')
test_df['text']  = test_df['text'].fillna('')


tfidf_pipeline = joblib.load(os.path.join(MODELS_DIR, 'tfidf_pipeline.joblib'))
print("  [1/4] TF-IDF pipeline")

import gensim.downloader as gensim_api
glove     = gensim_api.load('glove-wiki-gigaword-100')
glove_mlp = joblib.load(os.path.join(MODELS_DIR, 'glove_mlp.joblib'))
print("  [2/4] GloVe + MLP")

bert_dir       = os.path.join(MODELS_DIR, 'bert_final')
bert_tokenizer = AutoTokenizer.from_pretrained(bert_dir)
bert_model     = AutoModelForSequenceClassification.from_pretrained(bert_dir)
bert_model.eval()
print("  [3/4] DistilBERT")

lora_dir     = os.path.join(MODELS_DIR, 'lora_adapter')
roberta_tok  = AutoTokenizer.from_pretrained('roberta-large')
roberta_base = AutoModelForSequenceClassification.from_pretrained(
    'roberta-large', num_labels=2,
    id2label={0: 'Fake', 1: 'Real'}, label2id={'Fake': 0, 'Real': 1},
)
lora_model = PeftModel.from_pretrained(roberta_base, lora_dir)
lora_model.eval()
print("  [4/4] RoBERTa + LoRA")
print("All models ready.\n")



def _embed_glove(text: str) -> np.ndarray:
    tokens = [w for w in text.lower().split() if w.isalpha() and len(w) >= 2]
    vecs   = [glove[w] for w in tokens if w in glove]
    return np.mean(vecs, axis=0) if vecs else np.zeros(100)

def _label(idx: int, proba: float) -> str:
    tag = "🔴 FAKE" if idx == 0 else "🟢 REAL"
    bar = "█" * int(proba * 20) + "░" * (20 - int(proba * 20))
    return f"{tag}\n{bar}  {proba*100:.1f}%"

def predict_all(title: str, body: str):
    text = f"{title} {body}".strip()
    if not text:
        msg = "Enter a title or body above, then click Classify."
        return msg, msg, msg, msg

    # 1 — TF-IDF
    p1   = tfidf_pipeline.predict_proba([text])[0]
    out1 = _label(int(np.argmax(p1)), float(np.max(p1)))

    # 2 — GloVe
    emb  = _embed_glove(text).reshape(1, -1)
    p2   = glove_mlp.predict_proba(emb)[0]
    out2 = _label(int(np.argmax(p2)), float(np.max(p2)))

    # 3 — DistilBERT
    enc  = bert_tokenizer(text, return_tensors='pt', truncation=True, max_length=512)
    with torch.no_grad():
        p3 = torch.softmax(bert_model(**enc).logits, dim=-1)[0].numpy()
    out3 = _label(int(np.argmax(p3)), float(np.max(p3)))

    # 4 — RoBERTa + LoRA
    enc  = roberta_tok(text, return_tensors='pt', truncation=True, max_length=256)
    with torch.no_grad():
        p4 = torch.softmax(lora_model(**enc).logits, dim=-1)[0].numpy()
    out4 = _label(int(np.argmax(p4)), float(np.max(p4)))

    return out1, out2, out3, out4



def _to_samples(df_subset):
    """Convert dataframe rows → [[title, body], ...] for gr.Dataset."""
    rows = []
    for _, r in df_subset.iterrows():
        rows.append([r['title'], r['text']])
    return rows

def _random_samples():
    return gr.Dataset(samples=_to_samples(test_df.sample(5)))

def _real_samples():
    return gr.Dataset(samples=_to_samples(test_df[test_df.label == 1].sample(5)))

def _fake_samples():
    return gr.Dataset(samples=_to_samples(test_df[test_df.label == 0].sample(5)))



with gr.Blocks(title="Fake News Detector", theme=gr.themes.Soft()) as demo:

    gr.Markdown(
        "# 📰 Fake News Detector\n"
        "Enter a news article and compare four NLP classifiers — "
        "from keyword matching to Transformer fine-tuning."
    )

    with gr.Group():
        title_input = gr.Textbox(label="Title", placeholder="Article headline…", lines=1)
        body_input  = gr.Textbox(label="Body",  placeholder="Article text…",     lines=7)
        classify_btn = gr.Button("🔍 Classify", variant="primary", size="lg")

    gr.Markdown("### Results")
    with gr.Row():
        out1 = gr.Textbox(label="① TF-IDF + LogReg\nLec 2+4 · CPU · 0 params",      lines=3)
        out2 = gr.Textbox(label="② GloVe 100d + MLP\nLec 7 · CPU · 52K params",     lines=3)
        out3 = gr.Textbox(label="③ DistilBERT (full FT)\nLec 6+9 · 67M params",     lines=3)
        out4 = gr.Textbox(label="④ RoBERTa-large + LoRA\nLec 10 · 1.8M/355M params",lines=3)

    classify_btn.click(
        fn=predict_all,
        inputs=[title_input, body_input],
        outputs=[out1, out2, out3, out4],
    )
    # Also submit on Enter in the body field
    body_input.submit(
        fn=predict_all,
        inputs=[title_input, body_input],
        outputs=[out1, out2, out3, out4],
    )

    gr.Markdown("---\n### 📋 Examples — click any row to fill the inputs")

    with gr.Tabs():

        with gr.Tab("🎲 Random"):
            refresh_btn = gr.Button("🔄 New random examples", size="sm")
            random_ds = gr.Dataset(
                components=[title_input, body_input],
                headers=["Title", "Body"],
                samples=[["", ""] for _ in range(5)],
                label=None,
            )
            refresh_btn.click(fn=_random_samples, outputs=random_ds)

        with gr.Tab("✅ Real News"):
            real_refresh = gr.Button("🔄 New real examples", size="sm")
            real_ds = gr.Dataset(
                components=[title_input, body_input],
                headers=["Title", "Body"],
                samples=[["", ""] for _ in range(5)],
                label=None,
            )
            real_refresh.click(fn=_real_samples, outputs=real_ds)

        with gr.Tab("🔴 Fake News"):
            fake_refresh = gr.Button("🔄 New fake examples", size="sm")
            fake_ds = gr.Dataset(
                components=[title_input, body_input],
                headers=["Title", "Body"],
                samples=[["", ""] for _ in range(5)],
                label=None,
            )
            fake_refresh.click(fn=_fake_samples, outputs=fake_ds)

    demo.load(fn=_random_samples, outputs=random_ds)
    demo.load(fn=_real_samples,   outputs=real_ds)
    demo.load(fn=_fake_samples,   outputs=fake_ds)

    def _fill(row):
        return row[0], row[1]

    random_ds.click(fn=_fill, inputs=random_ds, outputs=[title_input, body_input])
    real_ds.click(  fn=_fill, inputs=real_ds,   outputs=[title_input, body_input])
    fake_ds.click(  fn=_fill, inputs=fake_ds,   outputs=[title_input, body_input])


if __name__ == '__main__':
    demo.launch()
