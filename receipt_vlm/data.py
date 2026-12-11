"""CORD-v2 dataset helpers (https://huggingface.co/datasets/naver-clova-ix/cord-v2).

Splits: train 800 / validation 100 / test 100 receipt images.
"""
import json

DATASET_ID = "naver-clova-ix/cord-v2"


def load_split(split: str, limit: int | None = None):
    from datasets import load_dataset

    ds = load_dataset(DATASET_ID, split=split)
    if limit:
        ds = ds.select(range(min(limit, len(ds))))
    return ds


def get_target(example) -> dict:
    """Return the structured label (`gt_parse`) of one CORD example."""
    return json.loads(example["ground_truth"])["gt_parse"]


def target_to_text(target: dict) -> str:
    """Compact JSON string used as the training answer."""
    return json.dumps(target, ensure_ascii=False)
