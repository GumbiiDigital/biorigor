# LoRA SFT on Apple Silicon with MLX

Use the supervised (`is_dpo == False`) training rows only. Preference pairs need
a DPO objective; see [`train_dpo_trl.py`](train_dpo_trl.py).

## 1. Install dependencies

```bash
pip install "mlx-lm[train]" datasets
```

## 2. Export and create a seeded, source-grouped train/valid split

This keeps the corpus `test` split untouched and groups training rows by their
source root ID before splitting 90/10 into `data/train.jsonl` and
`data/valid.jsonl`:

```bash
python - <<'PY'
import json
import random
from collections import defaultdict
from pathlib import Path
from datasets import load_dataset

rows = load_dataset(
    "GumbiiDigital/virtual-embryo-ai-scientist-corpus", "sft_dpo_pairs", split="train"
)
sft = [row for row in rows if not row["is_dpo"]]

groups = defaultdict(list)
for row in sft:
    src_ids = row.get("source_split_ids") or [row["id"]]
    groups[src_ids[0]].append({"messages": row["messages"]})

group_keys = sorted(groups)
random.Random(42).shuffle(group_keys)
n_valid = max(1, int(0.1 * len(group_keys)))
valid_keys = set(group_keys[:n_valid])

train_rows, valid_rows = [], []
for key in group_keys:
    (valid_rows if key in valid_keys else train_rows).extend(groups[key])

out = Path("data")
out.mkdir(parents=True, exist_ok=True)
for name, items in [("train.jsonl", train_rows), ("valid.jsonl", valid_rows)]:
    with (out / name).open("w", encoding="utf-8") as handle:
        for item in items:
            handle.write(json.dumps(item) + "\n")

print(f"Wrote {len(train_rows)} train and {len(valid_rows)} valid rows to {out}/")
PY
```

Expected layout for `--data ./data`:

```text
data/
  train.jsonl
  valid.jsonl
```

Each line is `{"messages": [{"role": ..., "content": ...}, ...]}` with the three
turns this corpus stores: `system`, `user`, `assistant`.

## 3. Train

Use a pre-quantized 4-bit MLX checkpoint (for lower memory) or a full-precision
Hugging Face checkpoint:

```bash
mlx_lm.lora \
  --model mlx-community/Qwen2.5-1.5B-Instruct-4bit \
  --train \
  --data ./data \
  --batch-size 1 \
  --iters 600 \
  --learning-rate 1e-5 \
  --num-layers 8 \
  --max-seq-length 2048 \
  --adapter-path adapters/embryo-scientist
```

## 4. Evaluate a prompt

```bash
mlx_lm.generate \
  --model mlx-community/Qwen2.5-1.5B-Instruct-4bit \
  --adapter-path adapters/embryo-scientist \
  --prompt "A candidate arm beat its parent on 19 of 20 draws but lost to its gene-permuted placebo on 12 of 20. Should it be uploaded?"
```

A model trained on this corpus should refuse the upload, ask for the
pre-registered win-rate bar, and label any local number as a local validation
surrogate (not an external test-server score).

## 5. Precision & Sequence-Length Notes

- **Precision:** `mlx-community/Qwen2.5-1.5B-Instruct-4bit` runs 4-bit QLoRA;
  swapping in `Qwen/Qwen2.5-1.5B-Instruct` runs in its full checkpoint precision
  and uses substantially more unified memory.
- **Sequence length & truncation:** Training SFT prompts reach ~1,400 characters
  and answers reach ~13,000 characters. Measure tokenized lengths with your
  target tokenizer and adjust `--max-seq-length` accordingly; examples longer
  than `--max-seq-length` are truncated during training.
- **Memory tuning:** Raise `--num-layers` last; it increases memory on every
  step.
