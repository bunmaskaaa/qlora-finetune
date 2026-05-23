# QLoRA Fine-Tuning — Mistral-7B on PubMedQA

Fine-tunes **Mistral-7B-Instruct-v0.2** using **QLoRA** (4-bit NF4 quantization + LoRA adapters) on the PubMedQA dataset for medical question answering. Tracks experiments with **MLflow**, serves via **FastAPI**, and publishes adapter weights to **HuggingFace Hub**.

## Why QLoRA?

Full fine-tuning of a 7B model requires ~112GB VRAM. QLoRA reduces this to ~10GB by:
1. Quantizing base weights to 4-bit NF4 (frozen)
2. Training only small low-rank adapter matrices (~0.5% of parameters)
3. Using double quantization + paged optimizers to minimize memory spikes

## Architecture

```
Mistral-7B-Instruct-v0.2 (frozen, 4-bit NF4)
        │
        ▼
LoRA Adapters (r=16, α=32)          ← only these are trained
  q_proj, k_proj, v_proj
  o_proj, gate_proj, up_proj, down_proj
        │
        ▼
SFTTrainer (supervised fine-tuning)
        │
        ▼
MLflow tracking (loss, perplexity, latency)
        │
        ▼
Adapter saved locally + pushed to HuggingFace Hub
        │
        ▼
FastAPI /generate endpoint
```

## Dataset

**PubMedQA** (pqa_labeled) — 1,000 expert-labeled biomedical Q&A pairs with research article contexts. Each example: `{context, question, long_answer, final_decision (yes/no/maybe)}`.

Split: 800 train / 100 val / 100 test.

## Setup

```bash
git clone https://github.com/YOUR_USERNAME/qlora-finetune
cd qlora-finetune
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

**GPU requirement:** A100 40GB recommended. Works on Google Colab Pro (A100 runtime) or Modal Labs free tier.

## Training

```bash
# Edit configs/qlora_config.yaml first (set your HF username)
python src/train.py --config configs/qlora_config.yaml
```

MLflow UI:
```bash
mlflow ui  # → http://localhost:5000
```

## Inference

```bash
# Serve the fine-tuned model
python src/serve.py --adapter outputs/YOUR_RUN_ID/adapter

# Test it
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"context": "Metformin is a first-line treatment for type 2 diabetes...", "question": "What is Metformin used for?"}'
```

## Push to HuggingFace Hub

```bash
huggingface-cli login
python scripts/push_to_hub.py \
  --adapter outputs/YOUR_RUN_ID/adapter \
  --repo YOUR_HF_USERNAME/mistral-7b-pubmedqa-qlora
```

## Results

| Metric | Value |
|---|---|
| Trainable params | ~0.5% of 7B |
| GPU memory | ~10GB (A100) |
| Training time (3 epochs) | ~45 min on A100 |
| Test perplexity | TBD after run |
| HuggingFace repo | [link after push] |

## Tech stack

- **Mistral-7B-Instruct-v0.2** — base model
- **QLoRA** (bitsandbytes + peft) — 4-bit NF4 quantization + LoRA adapters
- **TRL SFTTrainer** — supervised fine-tuning loop
- **MLflow** — experiment tracking (loss curves, hyperparams, perplexity)
- **FastAPI** — inference server with `/generate` and `/compare` endpoints
- **HuggingFace Hub** — adapter weight hosting

## Resume talking points

- Fine-tuned Mistral-7B on PubMedQA using QLoRA — reduced trainable parameters to 0.5% of 7B via LoRA adapters on all attention + MLP projection layers
- Used 4-bit NF4 double quantization (bitsandbytes) + paged AdamW to fit training in ~10GB VRAM vs ~112GB for full fine-tuning
- Tracked 3 hyperparameter configurations across epochs with MLflow — logged loss, perplexity, and samples/second per run
- Deployed adapter as FastAPI `/generate` endpoint; published weights to HuggingFace Hub for reproducibility
