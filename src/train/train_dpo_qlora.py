"""Train a targeted LoRA/QLoRA DPO alignment checkpoint using Hugging Face TRL."""

from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path
from typing import Any

from src.data.validate_dpo_dataset import validate_dpo_file
from src.eval.common import ROOT, load_yaml, write_json

DEFAULT_DPO_CONFIG = ROOT / "configs" / "dpo_qlora.yaml"


def resolve_training_plan(
    config_path: Path = DEFAULT_DPO_CONFIG,
    preset: str = "l4_24gb",
    train_path_override: Path | None = None,
    val_path_override: Path | None = None,
    output_dir: Path = ROOT / "checkpoints" / "qwen3-4b-dpo-lora",
) -> dict[str, Any]:
    cfg = load_yaml(config_path)
    presets = cfg["hardware_presets"]
    if preset not in presets:
        raise ValueError(f"Unknown hardware preset '{preset}'. Choose from: {sorted(presets.keys())}")

    train_path = train_path_override or (ROOT / cfg["dataset"]["train_path"])
    val_path = val_path_override or train_path.with_name("dpo_val.jsonl")

    return {
        "model_id": cfg["model_id"],
        "seed": int(cfg["seed"]),
        "preset": preset,
        "train_path": str(train_path),
        "val_path": str(val_path) if val_path.exists() else None,
        "output_dir": str(output_dir),
        "dpo": dict(cfg["dpo"]),
        "lora": dict(cfg["lora"]),
        "hardware": dict(presets[preset]),
    }


def _filter_kwargs_for_callable(fn: Any, candidate_kwargs: dict[str, Any]) -> dict[str, Any]:
    """Keep only parameters accepted by the installed TRL / Transformers version."""
    sig = inspect.signature(fn)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return candidate_kwargs
    allowed = set(sig.parameters.keys())
    return {k: v for k, v in candidate_kwargs.items() if k in allowed}


def run_dpo_training(plan: dict[str, Any], config_path: Path) -> dict[str, Any]:
    import torch
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import DPOConfig, DPOTrainer

    train_path = Path(plan["train_path"])
    ok, errors, stats = validate_dpo_file(train_path, dpo_config_path=config_path)
    if not ok:
        raise RuntimeError("DPO dataset preflight validation failed:\n" + "\n".join(errors))

    hw = plan["hardware"]
    dpo = plan["dpo"]
    lora = plan["lora"]
    out_dir = Path(plan["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(plan["model_id"], use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model_kwargs: dict[str, Any] = {"device_map": "auto"}
    if hw.get("load_in_4bit"):
        compute_dtype = torch.bfloat16 if hw.get("bf16") else torch.float16
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
    else:
        model_kwargs["torch_dtype"] = torch.bfloat16 if hw.get("bf16") else torch.float16

    print(f"[train_dpo] Loading {plan['model_id']} with preset='{plan['preset']}'...")
    model = AutoModelForCausalLM.from_pretrained(plan["model_id"], **model_kwargs)
    model.config.use_cache = False

    keep_cols = ["prompt", "chosen", "rejected"]
    train_ds = load_dataset("json", data_files=str(train_path), split="train")
    train_ds = train_ds.remove_columns([c for c in train_ds.column_names if c not in keep_cols])

    eval_ds = None
    if plan["val_path"] and Path(plan["val_path"]).exists():
        eval_ds = load_dataset("json", data_files=str(plan["val_path"]), split="train")
        eval_ds = eval_ds.remove_columns([c for c in eval_ds.column_names if c not in keep_cols])

    peft_config = LoraConfig(
        r=int(lora["r"]),
        lora_alpha=int(lora["lora_alpha"]),
        lora_dropout=float(lora["lora_dropout"]),
        bias=lora["bias"],
        task_type="CAUSAL_LM",
        target_modules=list(lora["target_modules"]),
    )

    raw_dpo_kwargs: dict[str, Any] = {
        "output_dir": str(out_dir),
        "seed": plan["seed"],
        "beta": float(dpo["beta"]),
        "loss_type": dpo["loss_type"],
        **({"loss_weights": dpo["loss_weights"]} if dpo.get("loss_weights") is not None else {}),
        "learning_rate": float(dpo["learning_rate"]),
        "lr_scheduler_type": dpo["lr_scheduler_type"],
        "warmup_ratio": float(dpo["warmup_ratio"]),
        "num_train_epochs": float(dpo["num_train_epochs"]),
        "max_length": int(dpo["max_length"]),
        "max_prompt_length": int(dpo["max_prompt_length"]),
        "per_device_train_batch_size": int(hw["per_device_train_batch_size"]),
        "gradient_accumulation_steps": int(hw["gradient_accumulation_steps"]),
        "gradient_checkpointing": bool(hw["gradient_checkpointing"]),
        "bf16": bool(hw["bf16"]),
        "fp16": bool(hw["fp16"]),
        "optim": hw["optim"],
        "logging_steps": int(dpo["logging_steps"]),
        "save_strategy": dpo["save_strategy"],
        "eval_strategy": "epoch" if eval_ds is not None else "no",
        "report_to": "none",
        "remove_unused_columns": False,
    }
    dpo_args = DPOConfig(**_filter_kwargs_for_callable(DPOConfig.__init__, raw_dpo_kwargs))

    trainer_sig = inspect.signature(DPOTrainer.__init__).parameters
    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": dpo_args,
        "train_dataset": train_ds,
        "eval_dataset": eval_ds,
        "peft_config": peft_config,
    }
    if "processing_class" in trainer_sig:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = DPOTrainer(**trainer_kwargs)
    print(f"[train_dpo] Starting DPO training on {len(train_ds)} pairs...")
    train_output = trainer.train()

    trainer.save_model(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))

    metrics = {
        "preset": plan["preset"],
        "model_id": plan["model_id"],
        "dataset_stats": stats,
        "train_runtime_sec": round(float(train_output.metrics.get("train_runtime", 0.0)), 2),
        "train_loss": round(float(train_output.metrics.get("train_loss", 0.0)), 4),
        "global_step": int(train_output.global_step),
        "adapter_dir": str(out_dir),
    }
    write_json(out_dir / "train_metrics.json", metrics)
    print(f"[train_dpo] Saved LoRA adapter & metrics to {out_dir}")
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(description="Run TRL QLoRA/LoRA DPO fine-tuning.")
    parser.add_argument("--config", type=Path, default=DEFAULT_DPO_CONFIG)
    parser.add_argument("--preset", choices=["a100_40gb", "l4_24gb", "t4_16gb"], default="l4_24gb")
    parser.add_argument("--train-file", type=Path, default=None)
    parser.add_argument("--val-file", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "checkpoints" / "qwen3-4b-dpo-lora")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    plan = resolve_training_plan(
        config_path=args.config,
        preset=args.preset,
        train_path_override=args.train_file,
        val_path_override=args.val_file,
        output_dir=args.output_dir,
    )
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0

    metrics = run_dpo_training(plan, config_path=args.config)
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())