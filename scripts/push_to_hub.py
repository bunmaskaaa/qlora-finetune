"""
Push LoRA adapter weights to HuggingFace Hub.

Usage:
    huggingface-cli login
    python scripts/push_to_hub.py --adapter outputs/YOUR_RUN_ID/adapter --repo YOUR_HF_USERNAME/mistral-7b-pubmedqa-qlora
"""

import argparse
import json
from pathlib import Path
from peft import PeftModel
from transformers import AutoTokenizer

def push(adapter_path: str, repo_id: str, private: bool = False):
    print(f"[hub] Pushing adapter from {adapter_path} to {repo_id}...")

    from peft import AutoPeftModelForCausalLM
    model = AutoPeftModelForCausalLM.from_pretrained(adapter_path)
    tokenizer = AutoTokenizer.from_pretrained(adapter_path)

    model.push_to_hub(repo_id, private=private)
    tokenizer.push_to_hub(repo_id, private=private)

    print(f"[hub] Done. View at: https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--repo", required=True, help="e.g. yourname/mistral-7b-pubmedqa-qlora")
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()
    push(args.adapter, args.repo, args.private)
