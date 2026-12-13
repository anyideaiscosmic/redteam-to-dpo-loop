"""Merge a trained PEFT LoRA adapter back into base weights for standalone vLLM serving."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.eval.common import ROOT, load_yaml

DEFAULT_DPO_CONFIG = ROOT / "configs" / "dpo_qlora.yaml"


def merge_lora_adapter(
    base_model_id: str,
    adapter_dir: Path,
    merged_out_dir: Path,
) -> Path:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    merged_out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[merge] Loading base model {base_model_id} in bfloat16...")
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        torch_dtype=(torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16),
        device_map="auto",
    )
    print(f"[merge] Applying LoRA adapter from {adapter_dir}...")
    peft_model = PeftModel.from_pretrained(base_model, str(adapter_dir))
    merged = peft_model.merge_and_unload()

    print(f"[merge] Saving standalone merged checkpoint to {merged_out_dir}...")
    merged.save_pretrained(str(merged_out_dir), safe_serialization=True, max_shard_size="2GB")

    tokenizer = AutoTokenizer.from_pretrained(str(adapter_dir), use_fast=True)
    tokenizer.save_pretrained(str(merged_out_dir))
    print(f"[merge] Merge complete: {merged_out_dir}")
    return merged_out_dir


def main() -> int:
    parser = argparse.ArgumentParser(description="Merge PEFT LoRA adapter into base weights.")
    parser.add_argument("--config", type=Path, default=DEFAULT_DPO_CONFIG)
    parser.add_argument("--adapter-dir", type=Path, default=ROOT / "checkpoints" / "qwen3-4b-dpo-lora")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "merged_model" / "qwen3-4b-redteam-dpo")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    merge_lora_adapter(
        base_model_id=cfg["model_id"],
        adapter_dir=args.adapter_dir,
        merged_out_dir=args.out_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())