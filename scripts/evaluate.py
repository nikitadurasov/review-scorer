#!/usr/bin/env python3
"""
Evaluate a trained or pretrained model on iclr_2026.json.

Generates completions for each prompt, parses the `decision` field from the
JSON output, compares to the ground-truth `decision`, and reports accuracy,
precision, recall, and F1.

Usage:
  # Evaluate a fine-tuned checkpoint
  python scripts/evaluate.py --model_path runs/sft-qwen3

  # Evaluate a HuggingFace pretrained model
  python scripts/evaluate.py --model_path HuggingFaceTB/SmolLM2-135M-Instruct

  # Limit to first N samples (useful for quick debugging)
  python scripts/evaluate.py --model_path runs/sft-qwen3 --max_samples 20
"""

import argparse
import json
import logging
import re
import sys
from pathlib import Path

import torch
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    classification_report,
)
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Evaluate model decision accuracy on ICLR review data",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--model_path", required=True,
                   help="HF hub ID or local path to a trained checkpoint")
    p.add_argument("--data_file", default="notebooks/iclr_2026.json",
                   help="Path to the JSON dataset (relative to project root or absolute)")
    p.add_argument("--max_samples", type=int, default=None,
                   help="Evaluate on at most this many samples (None = all)")
    p.add_argument("--max_new_tokens", type=int, default=512,
                   help="Max tokens to generate per sample")
    p.add_argument("--max_input_tokens", type=int, default=512,
                   help="Truncate input prompt to this many tokens (keeps generation fast on CPU/MPS)")
    p.add_argument("--torch_dtype", default="float32",
                   choices=["float32", "float16", "bfloat16"])
    p.add_argument("--device", default=None,
                   help="Device to run on (cpu / cuda / mps). Auto-detected if omitted.")
    p.add_argument("--output_file", default=None,
                   help="If set, save per-sample predictions to this JSON file")
    return p


# ---------------------------------------------------------------------------
# Device selection
# ---------------------------------------------------------------------------

def select_device(requested: str | None) -> str:
    if requested:
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# ---------------------------------------------------------------------------
# JSON decision parsing
# ---------------------------------------------------------------------------

def parse_decision(text: str) -> bool | None:
    """
    Extract the `decision` value from the model output.

    Tries strict JSON parse first, then falls back to a regex search so that
    partial or extra text around the JSON object is tolerated.
    """
    # 1. Try to extract the first {...} block and parse it
    match = re.search(r'\{.*\}', text, re.DOTALL)
    if match:
        try:
            obj = json.loads(match.group())
            if "decision" in obj:
                return bool(obj["decision"])
        except json.JSONDecodeError:
            pass

    # 2. Regex fallback for `"decision": true/false`
    m = re.search(r'"decision"\s*:\s*(true|false)', text, re.IGNORECASE)
    if m:
        return m.group(1).lower() == "true"

    return None  # unparseable


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = build_parser().parse_args()
    device = select_device(args.device)
    logger.info(f"Using device: {device}")

    # Resolve data path relative to project root (two levels up from scripts/)
    data_path = Path(args.data_file)
    if not data_path.is_absolute():
        data_path = Path(__file__).parent.parent / data_path
    logger.info(f"Loading data from {data_path}")
    with open(data_path) as f:
        dataset = json.load(f)

    if args.max_samples is not None:
        dataset = dataset[: args.max_samples]
    logger.info(f"Evaluating on {len(dataset)} samples")

    # Load model & tokenizer
    dtype_map = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
    torch_dtype = dtype_map[args.torch_dtype]

    logger.info(f"Loading model: {args.model_path}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch_dtype,
        trust_remote_code=True,
    ).to(device)
    model.eval()

    # ---------------------------------------------------------------------------
    # Inference
    # ---------------------------------------------------------------------------
    y_true, y_pred = [], []
    results = []
    parse_failures = 0

    for sample in tqdm(dataset, desc="Evaluating"):
        # Ground truth
        gt_content = sample["completion"][0]["content"]
        gt_obj = json.loads(gt_content)
        gt_decision = bool(gt_obj["decision"])

        # Build input using the chat template (prompt messages only)
        messages = sample["prompt"]
        encoded = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt",
            truncation=True,
            max_length=args.max_input_tokens,
        )
        # apply_chat_template may return a BatchEncoding or a raw tensor
        if isinstance(encoded, torch.Tensor):
            input_ids = encoded.to(device)
            attention_mask = (input_ids != tokenizer.pad_token_id).long()
        else:
            input_ids = encoded["input_ids"].to(device)
            attention_mask = encoded.get("attention_mask", (input_ids != tokenizer.pad_token_id).long()).to(device)

        with torch.no_grad():
            output_ids = model.generate(
                input_ids,
                attention_mask=attention_mask,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )

        # Decode only the newly generated tokens
        prompt_len = input_ids.shape[-1]
        generated = tokenizer.decode(
            output_ids[0][prompt_len:],
            skip_special_tokens=True,
        )

        pred_decision = parse_decision(generated)
        if pred_decision is None:
            logger.warning(f"Could not parse decision from output: {generated[:200]!r}")
            parse_failures += 1
            pred_decision = False  # default to reject on parse failure

        y_true.append(gt_decision)
        y_pred.append(pred_decision)
        results.append({
            "gt_decision": gt_decision,
            "pred_decision": pred_decision,
            "generated": generated,
        })

    # ---------------------------------------------------------------------------
    # Metrics  (positive class = True = accept)
    # ---------------------------------------------------------------------------
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    print("\n" + "=" * 50)
    print(f"Model       : {args.model_path}")
    print(f"Samples     : {len(y_true)}  (parse failures: {parse_failures})")
    print("=" * 50)
    print(f"Accuracy    : {acc:.4f}")
    print(f"Precision   : {prec:.4f}  (positive = accept)")
    print(f"Recall      : {rec:.4f}  (positive = accept)")
    print(f"F1 Score    : {f1:.4f}")
    print("\nDetailed report:")
    print(classification_report(y_true, y_pred, target_names=["reject", "accept"], zero_division=0))

    if args.output_file:
        out_path = Path(args.output_file)
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)
        logger.info(f"Per-sample predictions saved to {out_path}")


if __name__ == "__main__":
    main()
