"""Run the model on a CORD split, save predictions (JSONL) and print metrics.

Zero-shot:   python scripts/infer.py --out predictions/zeroshot.jsonl
Fine-tuned:  python scripts/infer.py --adapter outputs/lora/final --out predictions/finetuned.jsonl
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from receipt_vlm.data import get_target, load_split
from receipt_vlm.metrics import evaluate
from receipt_vlm.model import DEFAULT_MODEL_ID, MAX_PIXELS, load_model, load_processor, generate
from receipt_vlm.prompts import PROMPT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    ap.add_argument("--adapter", default=None, help="path to a LoRA adapter (omit for zero-shot)")
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--max-pixels", type=int, default=MAX_PIXELS)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    ds = load_split(args.split, args.limit)
    processor = load_processor(args.model_id, max_pixels=args.max_pixels)
    model = load_model(args.model_id, adapter=args.adapter)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    records, t0 = [], time.time()
    with open(args.out, "w", encoding="utf-8") as f:
        for start in range(0, len(ds), args.batch_size):
            batch = ds.select(range(start, min(start + args.batch_size, len(ds))))
            preds = generate(model, processor, [ex["image"] for ex in batch], PROMPT, args.max_new_tokens)
            for i, (ex, pred) in enumerate(zip(batch, preds)):
                rec = {"idx": start + i, "prediction": pred, "ground_truth": get_target(ex)}
                records.append(rec)
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"[{len(records)}/{len(ds)}] {time.time() - t0:.0f}s", flush=True)

    metrics = evaluate(records)
    metrics["seconds_per_image"] = (time.time() - t0) / max(len(records), 1)
    metrics_path = os.path.splitext(args.out)[0] + "_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: v for k, v in metrics.items() if k != "per_field_f1"}, indent=2))
    print("saved", args.out, "and", metrics_path)


if __name__ == "__main__":
    main()
