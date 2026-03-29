#!/usr/bin/env python3
"""
Launch script for SFT fine-tuning.

Usage examples:

  # Run with a config file (recommended)
  python scripts/train_sft.py --config configs/sft_qwen3.yaml

  # Config file + CLI override
  python scripts/train_sft.py --config configs/sft_qwen3.yaml --learning_rate 1e-4

  # No config file, pure CLI
  python scripts/train_sft.py --model_name Qwen/Qwen2.5-1.5B-Instruct --no_lora
"""

import argparse
import sys
from pathlib import Path

import yaml

# make src importable when running from project root
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from trl import SFTConfig

from sft_trainer import DataConfig, LoraParams, ModelConfig, train


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def load_yaml_config(path: str) -> dict:
    """Load YAML and flatten nested sections into a single dict."""
    with open(path) as f:
        raw = yaml.safe_load(f)
    flat = {}
    for section in raw.values():
        if isinstance(section, dict):
            flat.update(section)
    return flat


def merge(yaml_values: dict, cli_args: argparse.Namespace) -> argparse.Namespace:
    """
    Start from YAML defaults, then apply any CLI value that was explicitly set
    (i.e. differs from the argparse default).
    """
    parser_defaults = vars(build_parser().parse_args([]))

    merged = dict(yaml_values)
    for key, cli_val in vars(cli_args).items():
        if key == "config":
            continue
        # Override YAML if the user actually passed this flag on the CLI
        if cli_val != parser_defaults.get(key):
            merged[key] = cli_val

    # Fill in any key that exists in argparse but not in YAML
    for key, default in parser_defaults.items():
        merged.setdefault(key, default)

    return argparse.Namespace(**merged)


# ──────────────────────────────────────────────────────────────────────────────
# Argument parser
# ──────────────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="SFT fine-tuning with TRL SFTTrainer",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    p.add_argument("--config", default=None,
                   help="Path to YAML config (e.g. configs/sft_qwen3.yaml). "
                        "CLI flags override YAML values.")

    # ── Model ──────────────────────────────────────────────────────────────
    p.add_argument("--model_name", default="Qwen/Qwen3-0.6B")
    p.add_argument("--torch_dtype", default="bfloat16",
                   choices=["float32", "float16", "bfloat16"])
    p.add_argument("--attn_implementation", default="flash_attention_2",
                   choices=["eager", "sdpa", "flash_attention_2"])
    p.add_argument("--use_qlora", action="store_true", default=False)

    # ── LoRA ───────────────────────────────────────────────────────────────
    p.add_argument("--no_lora", action="store_true", default=False)
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--target_modules", nargs="+",
                   default=["q_proj", "k_proj", "v_proj", "o_proj",
                             "gate_proj", "up_proj", "down_proj"])

    # ── Data ───────────────────────────────────────────────────────────────
    p.add_argument("--train_file", default="notebooks/iclr_2026.json")
    p.add_argument("--val_split", type=float, default=0.05)
    p.add_argument("--max_seq_length", type=int, default=4096)

    # ── Training ───────────────────────────────────────────────────────────
    p.add_argument("--output_dir", default="runs/sft-qwen3")
    p.add_argument("--num_train_epochs", type=int, default=3)
    p.add_argument("--per_device_train_batch_size", type=int, default=1)
    p.add_argument("--per_device_eval_batch_size", type=int, default=1)
    p.add_argument("--gradient_accumulation_steps", type=int, default=8)
    p.add_argument("--learning_rate", type=float, default=2e-4)
    p.add_argument("--warmup_ratio", type=float, default=0.03)
    p.add_argument("--lr_scheduler_type", default="cosine")
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--logging_steps", type=int, default=10)
    p.add_argument("--eval_strategy", default="epoch",
                   choices=["no", "steps", "epoch"])
    p.add_argument("--save_strategy", default="epoch",
                   choices=["no", "steps", "epoch"])
    p.add_argument("--save_total_limit", type=int, default=2)
    p.add_argument("--load_best_model_at_end", action="store_true", default=True)
    p.add_argument("--bf16", action="store_true", default=True)
    p.add_argument("--fp16", action="store_true", default=False)
    p.add_argument("--gradient_checkpointing", action="store_true", default=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--report_to", default="none")
    p.add_argument("--run_name", default=None)
    p.add_argument("--packing", action="store_true", default=False)

    return p


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main():
    parser = build_parser()
    cli_args = parser.parse_args()

    # Load YAML first, then let CLI flags override
    if cli_args.config:
        yaml_values = load_yaml_config(cli_args.config)
        args = merge(yaml_values, cli_args)
    else:
        args = cli_args

    model_config = ModelConfig(
        model_name_or_path=args.model_name,
        torch_dtype=args.torch_dtype,
        attn_implementation=args.attn_implementation,
        use_qlora=args.use_qlora,
    )

    # "enabled" key comes from YAML lora.enabled; --no_lora always wins
    lora_enabled = getattr(args, "enabled", True) and not args.no_lora
    lora_params = LoraParams(
        enabled=lora_enabled,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=args.target_modules,
    )

    data_config = DataConfig(
        train_file=args.train_file,
        val_split=args.val_split,
        max_seq_length=args.max_seq_length,
    )

    sft_config = SFTConfig(
        output_dir=args.output_dir,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type=args.lr_scheduler_type,
        weight_decay=args.weight_decay,
        logging_steps=args.logging_steps,
        eval_strategy=args.eval_strategy,
        save_strategy=args.save_strategy,
        save_total_limit=args.save_total_limit,
        load_best_model_at_end=args.load_best_model_at_end,
        bf16=args.bf16,
        fp16=args.fp16,
        gradient_checkpointing=args.gradient_checkpointing,
        seed=args.seed,
        report_to=args.report_to,
        run_name=args.run_name or Path(args.output_dir).name,
        max_length=args.max_seq_length,
        dataset_text_field=None,
        packing=args.packing,
    )

    train(model_config, lora_params, data_config, sft_config)


if __name__ == "__main__":
    main()
