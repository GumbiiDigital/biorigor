"""Load all 6 configurations of the Virtual Embryo Open-Science & AI-Scientist Corpus.

    pip install datasets
    python examples/load_corpus.py
"""

from __future__ import annotations

from datasets import load_dataset

DATASET_ID = "GumbiiDigital/virtual-embryo-ai-scientist-corpus"
CONFIGS = [
    ("literature_qa", ["train", "test"]),
    ("hypothesis_placebo_experiments", ["train", "test"]),
    ("agent_scientist_trajectories", ["train", "test"]),
    ("sft_dpo_pairs", ["train", "test"]),
    ("rigor_benchmark", ["test"]),
    ("base_vs_tuned_showcase", ["test"]),
]


def main() -> None:
    total = 0
    for config_name, splits in CONFIGS:
        counts = []
        for split in splits:
            ds = load_dataset(DATASET_ID, config_name, split=split)
            counts.append(f"{split}={len(ds)}")
            total += len(ds)
        print(f"{config_name:32s} " + ", ".join(counts))
    print(f"Total rows: {total}")


if __name__ == "__main__":
    main()
