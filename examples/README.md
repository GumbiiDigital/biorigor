# Examples

Runnable scripts and training recipes for both `biorigor` (CPU-only data/citation auditing) and the `GumbiiDigital/virtual-embryo-ai-scientist-corpus` dataset:

- [`quickstart_anndata.py`](quickstart_anndata.py) — Run a built-in open-biology demo or audit your own `.h5ad` file and write `rigor_report.html` + `rigor_report.json`.
- [`load_corpus.py`](load_corpus.py) — Load all 6 configurations of `GumbiiDigital/virtual-embryo-ai-scientist-corpus` from Hugging Face and inspect split counts.
- [`train_dpo_trl.py`](train_dpo_trl.py) — Fine-tune a rigor referee with DPO (`trl` + `peft`) on the `sft_dpo_pairs` preference pairs.
- [`train_lora_mlx.md`](train_lora_mlx.md) — Fine-tune a LoRA SFT model on Apple Silicon with `mlx_lm`.
