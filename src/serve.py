"""
FastAPI Inference Server
Loads base model + LoRA adapter and serves a /generate endpoint.

Usage:
    python src/serve.py --adapter outputs/YOUR_RUN_ID/adapter
"""

import argparse
import time
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
import uvicorn

app = FastAPI(title="QLoRA PubMedQA Inference", version="1.0")

# Global model/tokenizer (loaded once at startup)
model = None
tokenizer = None
adapter_path_global = None
BASE_MODEL = "mistralai/Mistral-7B-Instruct-v0.2"


def load_model(adapter_path: str):
    global model, tokenizer, adapter_path_global
    print(f"[serve] Loading base model {BASE_MODEL}...")
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, quantization_config=bnb, device_map="auto", trust_remote_code=True
    )
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token

    print(f"[serve] Loading adapter from {adapter_path}...")
    model = PeftModel.from_pretrained(base, adapter_path)
    model.eval()
    adapter_path_global = adapter_path
    print("[serve] Ready.")


class GenerateRequest(BaseModel):
    context: str
    question: str
    max_new_tokens: int = 256
    temperature: float = 0.1


class GenerateResponse(BaseModel):
    answer: str
    latency_ms: int
    model: str
    adapter: str


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/generate", response_model=GenerateResponse)
def generate(req: GenerateRequest):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")

    context = req.context[:2000]
    prompt = (
        f"<s>[INST] You are a medical expert. Answer the question using only the context.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {req.question} [/INST]\n\n"
    )

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    t0 = time.time()
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=req.max_new_tokens,
            temperature=req.temperature,
            do_sample=req.temperature > 0,
            pad_token_id=tokenizer.eos_token_id,
        )
    latency_ms = int((time.time() - t0) * 1000)

    generated = output[0][inputs["input_ids"].shape[1]:]
    answer = tokenizer.decode(generated, skip_special_tokens=True).strip()

    return GenerateResponse(
        answer=answer,
        latency_ms=latency_ms,
        model=BASE_MODEL,
        adapter=adapter_path_global,
    )


@app.get("/compare")
def compare(context: str, question: str):
    """Compare base model vs fine-tuned response side by side."""
    # Fine-tuned response
    ft_resp = generate(GenerateRequest(context=context, question=question))

    return {
        "question": question,
        "finetuned": {"answer": ft_resp.answer, "latency_ms": ft_resp.latency_ms},
        "note": "Add base model endpoint for before/after comparison",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", required=True, help="Path to saved adapter weights")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    load_model(args.adapter)
    uvicorn.run(app, host="0.0.0.0", port=args.port)
