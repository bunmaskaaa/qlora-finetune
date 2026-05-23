"""
QLoRA Fine-Tuning — Mistral-7B on PubMedQA
==========================================
Fine-tunes Mistral-7B-Instruct-v0.2 using QLoRA (4-bit NF4 + LoRA adapters)
on PubMedQA for medical question answering.

Recommended GPU: A100 40GB (Google Colab Pro) or 2x T4 16GB.
Free option: Google Colab A100 runtime or Modal Labs.

Usage:
    python src/train.py --config configs/qlora_config.yaml
"""

import json
import time
import argparse
import yaml
from pathlib import Path
from datetime import datetime

import torch
from datasets import load_dataset, DatasetDict
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
    EarlyStoppingCallback,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, TaskType
from trl import SFTTrainer
import mlflow


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def load_pubmedqa(max_seq_length=512):
    """Load PubMedQA pqa_labeled (1k expert-labeled examples) and format for instruction tuning."""
    print("[data] Loading PubMedQA...")
    ds = load_dataset("qiaojin/PubMedQA", "pqa_labeled", split="train")

    def format_example(ex):
        context = " ".join(ex["context"]["contexts"])[:1500]
        prompt = (
            f"<s>[INST] You are a medical expert. Answer the question using only the context.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {ex['question']} [/INST]\n\n"
            f"Answer ({ex['final_decision']}): {ex['long_answer']} </s>"
        )
        return {"text": prompt}

    ds = ds.map(format_example, remove_columns=ds.column_names)
    splits = ds.train_test_split(test_size=0.2, seed=42)
    val_test = splits["test"].train_test_split(test_size=0.5, seed=42)

    return DatasetDict({
        "train": splits["train"],
        "validation": val_test["train"],
        "test": val_test["test"],
    })


def load_model(model_id, cfg):
    print(f"[model] Loading {model_id} in 4-bit NF4...")
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_id, quantization_config=bnb, device_map="auto", trust_remote_code=True
    )
    model.config.use_cache = False

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = prepare_model_for_kbit_training(model)

    lora = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=cfg["lora"]["r"],
        lora_alpha=cfg["lora"]["alpha"],
        target_modules=cfg["lora"]["target_modules"],
        lora_dropout=cfg["lora"]["dropout"],
        bias="none",
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    return model, tokenizer


def train(cfg):
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(cfg["output_dir"]) / run_id

    mlflow.set_tracking_uri(cfg.get("mlflow_uri", "mlruns"))
    mlflow.set_experiment(cfg.get("mlflow_experiment", "qlora-pubmedqa"))

    with mlflow.start_run(run_name=f"qlora_{run_id}"):
        mlflow.log_params({
            "model": cfg["model_id"],
            "lora_r": cfg["lora"]["r"],
            "lora_alpha": cfg["lora"]["alpha"],
            "lora_dropout": cfg["lora"]["dropout"],
            "lr": cfg["training"]["learning_rate"],
            "epochs": cfg["training"]["num_epochs"],
            "batch_size": cfg["training"]["per_device_train_batch_size"],
            "dataset": "PubMedQA-pqa_labeled",
        })

        model, tokenizer = load_model(cfg["model_id"], cfg)
        dataset = load_pubmedqa(cfg["training"]["max_seq_length"])
        print(f"[data] Train: {len(dataset['train'])} | Val: {len(dataset['validation'])} | Test: {len(dataset['test'])}")

        args = TrainingArguments(
            output_dir=str(output_dir),
            num_train_epochs=cfg["training"]["num_epochs"],
            per_device_train_batch_size=cfg["training"]["per_device_train_batch_size"],
            per_device_eval_batch_size=cfg["training"]["per_device_eval_batch_size"],
            gradient_accumulation_steps=cfg["training"]["gradient_accumulation_steps"],
            learning_rate=cfg["training"]["learning_rate"],
            lr_scheduler_type="cosine",
            warmup_ratio=0.05,
            weight_decay=0.01,
            bf16=True,
            logging_steps=10,
            eval_steps=50,
            save_steps=50,
            evaluation_strategy="steps",
            save_strategy="steps",
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            report_to="none",
            optim="paged_adamw_8bit",
            max_grad_norm=0.3,
            group_by_length=True,
        )

        trainer = SFTTrainer(
            model=model,
            train_dataset=dataset["train"],
            eval_dataset=dataset["validation"],
            tokenizer=tokenizer,
            args=args,
            dataset_text_field="text",
            max_seq_length=cfg["training"]["max_seq_length"],
            callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
        )

        print("[train] Starting fine-tuning...")
        t0 = time.time()
        result = trainer.train()
        elapsed = time.time() - t0

        mlflow.log_metrics({
            "train_loss": result.training_loss,
            "train_runtime_sec": elapsed,
        })

        adapter_path = output_dir / "adapter"
        model.save_pretrained(str(adapter_path))
        tokenizer.save_pretrained(str(adapter_path))
        print(f"[save] Adapter saved to {adapter_path}")

        test_results = trainer.evaluate(dataset["test"])
        perplexity = torch.exp(torch.tensor(test_results["eval_loss"])).item()
        mlflow.log_metrics({
            "test_loss": test_results["eval_loss"],
            "test_perplexity": perplexity,
        })
        print(f"[eval] Test loss: {test_results['eval_loss']:.4f} | Perplexity: {perplexity:.2f}")

        meta = {
            "run_id": run_id,
            "model_id": cfg["model_id"],
            "adapter_path": str(adapter_path),
            "train_loss": result.training_loss,
            "test_loss": test_results["eval_loss"],
            "test_perplexity": perplexity,
            "elapsed_sec": elapsed,
        }
        with open(output_dir / "run_meta.json", "w") as f:
            json.dump(meta, f, indent=2)

        print(f"\n[done] Adapter: {adapter_path}")
        print(f"       Push: python scripts/push_to_hub.py --adapter {adapter_path}")
        return str(adapter_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/qlora_config.yaml")
    args = parser.parse_args()
    train(load_config(args.config))
