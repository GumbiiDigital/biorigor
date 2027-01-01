"""DPO fine-tune on the corpus preference pairs (TRL + PEFT).

    pip install "datasets>=3.0" "trl>=0.15" "peft>=0.14" "transformers>=4.48" "accelerate>=1.0"
    python examples/train_dpo_trl.py --dataset GumbiiDigital/virtual-embryo-ai-scientist-corpus

Both DPO task types are used. Every preference pair was built so that the
chosen answer demands a matched placebo check and labels each local number as a
local surrogate, while the rejected answer skips that discipline.
"""

from __future__ import annotations

import argparse

from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig, DPOTrainer

SYSTEM = (
    "You are a red-team scientific reviewer for computational biology and "
    "single-cell spatial modeling. You separate server-scored results from local "
    "surrogates, you demand a matched placebo control and >=75% paired-draw win "
    "rate for every claimed gain, and you never report a local surrogate number "
    "as if it were a held-out benchmark score."
)


def _to_conversational(row: dict) -> dict:
    """Format a corpus DPO row as conversational messages so TRL applies the chat template."""
    system_text = SYSTEM
    messages = row.get("messages") or []
    if messages and messages[0].get("role") == "system" and messages[0].get("content"):
        system_text = messages[0]["content"]
    return {
        "prompt": [
            {"role": "system", "content": system_text},
            {"role": "user", "content": row["prompt"]},
        ],
        "chosen": [{"role": "assistant", "content": row["chosen"]}],
        "rejected": [{"role": "assistant", "content": row["rejected"]}],
    }


def load_pairs(dataset_id: str):
    pairs = load_dataset(dataset_id, "sft_dpo_pairs", split="train")
    pairs = pairs.filter(lambda row: row["is_dpo"])
    return pairs.map(_to_conversational, remove_columns=pairs.column_names)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="GumbiiDigital/virtual-embryo-ai-scientist-corpus")
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--output-dir", default="outputs/dpo-embryo-scientist")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(args.model, device_map="auto")
    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    config = DPOConfig(
        output_dir=args.output_dir,
        beta=0.1,
        max_length=2048,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=8,
        learning_rate=5e-6,
        num_train_epochs=1,
        logging_steps=10,
        save_strategy="epoch",
    )
    trainer = DPOTrainer(
        model=model,
        args=config,
        train_dataset=load_pairs(args.dataset),
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    trainer.train()
    trainer.save_model(args.output_dir)


if __name__ == "__main__":
    main()
