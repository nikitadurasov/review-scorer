"""
SFT fine-tuning logic using TRL's SFTTrainer.

Data format expected (TRL prompt/completion style):
    [
        {
            "prompt": [{"role": "system", ...}, {"role": "user", ...}],
            "completion": [{"role": "assistant", ...}]
        },
        ...
    ]
"""

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from trl import SFTTrainer, SFTConfig

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Config dataclasses
# ---------------------------------------------------------------------------

@dataclass
class ModelConfig:
    model_name_or_path: str = "Qwen/Qwen3-0.6B"
    torch_dtype: str = "bfloat16"         # float32 | float16 | bfloat16
    attn_implementation: str = "flash_attention_2"  # eager | sdpa | flash_attention_2
    use_qlora: bool = False               # 4-bit quantization + LoRA


@dataclass
class LoraParams:
    enabled: bool = True
    r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: list[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj",
                                  "gate_proj", "up_proj", "down_proj"]
    )
    bias: str = "none"


@dataclass
class DataConfig:
    train_file: str = "notebooks/iclr_2026.json"
    val_split: float = 0.05              # fraction held out for validation
    max_seq_length: int = 4096


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_dataset(data_config: DataConfig, tokenizer) -> tuple[Dataset, Dataset]:
    """Load JSON file and return train/val HuggingFace Datasets."""
    path = Path(data_config.train_file)
    if not path.is_absolute():
        # resolve relative to project root (two levels up from src/)
        path = Path(__file__).parent.parent / path

    logger.info(f"Loading data from {path}")
    with open(path) as f:
        raw = json.load(f)

    # Merge prompt messages + completion messages into a single `messages` list.
    # TRL SFTTrainer with a chat-template tokenizer will apply_chat_template and
    # only compute loss on the assistant turn when train_on_responses_only=True.
    def make_messages(sample: dict) -> dict:
        messages = list(sample["prompt"]) + list(sample["completion"])
        return {"messages": messages}

    records = [make_messages(s) for s in raw]
    dataset = Dataset.from_list(records)

    if data_config.val_split > 0:
        split = dataset.train_test_split(
            test_size=data_config.val_split, seed=42, shuffle=True
        )
        return split["train"], split["test"]

    return dataset, None


# ---------------------------------------------------------------------------
# Model / tokenizer
# ---------------------------------------------------------------------------

def load_tokenizer(model_config: ModelConfig) -> AutoTokenizer:
    tokenizer = AutoTokenizer.from_pretrained(
        model_config.model_name_or_path,
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


def load_model(model_config: ModelConfig) -> AutoModelForCausalLM:
    dtype_map = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
    torch_dtype = dtype_map[model_config.torch_dtype]

    quant_config = None
    if model_config.use_qlora:
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch_dtype,
            bnb_4bit_use_double_quant=True,
        )

    kwargs = dict(
        pretrained_model_name_or_path=model_config.model_name_or_path,
        torch_dtype=torch_dtype,
        trust_remote_code=True,
    )
    if quant_config is not None:
        kwargs["quantization_config"] = quant_config
    # flash attention may not be available everywhere; fall back gracefully
    try:
        kwargs["attn_implementation"] = model_config.attn_implementation
        model = AutoModelForCausalLM.from_pretrained(**kwargs)
    except (ValueError, ImportError):
        logger.warning(
            f"attn_implementation={model_config.attn_implementation!r} not available, "
            "falling back to 'eager'."
        )
        kwargs["attn_implementation"] = "eager"
        model = AutoModelForCausalLM.from_pretrained(**kwargs)

    model.config.use_cache = False
    return model


def apply_lora(model, lora_params: LoraParams):
    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_params.r,
        lora_alpha=lora_params.lora_alpha,
        lora_dropout=lora_params.lora_dropout,
        target_modules=lora_params.target_modules,
        bias=lora_params.bias,
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()
    return model


# ---------------------------------------------------------------------------
# Main training entry point
# ---------------------------------------------------------------------------

def train(
    model_config: ModelConfig,
    lora_params: LoraParams,
    data_config: DataConfig,
    training_args: SFTConfig,
):
    logging.basicConfig(level=logging.INFO)

    tokenizer = load_tokenizer(model_config)
    train_dataset, eval_dataset = load_dataset(data_config, tokenizer)

    train_dataset = train_dataset.select(range(32))
    eval_dataset = eval_dataset.select(range(32))

    logger.info(f"Train size: {len(train_dataset)}")
    if eval_dataset:
        logger.info(f"Val size: {len(eval_dataset)}")

    model = load_model(model_config)

    peft_config = None
    if lora_params.enabled and not model_config.use_qlora:
        # For QLoRA, peft is handled by passing peft_config to SFTTrainer directly
        # so TRL can prepare it correctly after quantization.
        pass

    if lora_params.enabled:
        peft_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=lora_params.r,
            lora_alpha=lora_params.lora_alpha,
            lora_dropout=lora_params.lora_dropout,
            target_modules=lora_params.target_modules,
            bias=lora_params.bias,
        )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        peft_config=peft_config,
    )

    logger.info("Starting training...")
    trainer.train()

    logger.info(f"Saving model to {training_args.output_dir}")
    trainer.save_model(training_args.output_dir)
    tokenizer.save_pretrained(training_args.output_dir)

    logger.info("Done.")
