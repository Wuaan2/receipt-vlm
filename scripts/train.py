"""LoRA fine-tuning of Qwen2.5-VL on CORD-v2.

python scripts/train.py --output-dir outputs/lora
Only the language model's linear layers get LoRA adapters; the vision encoder
and the MLP merger stay frozen. The loss is computed on the answer tokens only.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from peft import LoraConfig, get_peft_model
from transformers import Trainer, TrainingArguments

from receipt_vlm.data import get_target, load_split, target_to_text
from receipt_vlm.model import (DEFAULT_MODEL_ID, LLM_LORA_TARGETS, MAX_PIXELS, build_messages,
                               load_model, load_processor)
from receipt_vlm.prompts import PROMPT


class Collator:
    """Turns raw CORD examples into model inputs; masks everything except the answer."""

    def __init__(self, processor):
        self.processor = processor
        tok = processor.tokenizer
        self.header = tok("<|im_start|>assistant\n", add_special_tokens=False)["input_ids"]
        self.pad_id = tok.pad_token_id

    def _answer_start(self, ids: list[int]) -> int:
        h = self.header
        for pos in range(len(ids) - len(h), -1, -1):  # last assistant header
            if ids[pos : pos + len(h)] == h:
                return pos + len(h)
        raise ValueError("assistant header not found")

    def __call__(self, examples):
        self.processor.tokenizer.padding_side = "right"
        images = [ex["image"].convert("RGB") for ex in examples]
        texts = [
            self.processor.apply_chat_template(
                build_messages(PROMPT, target_to_text(get_target(ex))), tokenize=False, add_generation_prompt=False
            )
            for ex in examples
        ]
        batch = self.processor(text=texts, images=images, padding=True, return_tensors="pt")
        labels = batch["input_ids"].clone()
        labels[batch["attention_mask"] == 0] = -100
        for i, ids in enumerate(batch["input_ids"].tolist()):
            labels[i, : self._answer_start(ids)] = -100
        batch["labels"] = labels
        return batch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    ap.add_argument("--output-dir", default="outputs/lora")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--max-pixels", type=int, default=MAX_PIXELS)
    ap.add_argument("--max-train-samples", type=int, default=None)
    ap.add_argument("--max-eval-samples", type=int, default=50)
    ap.add_argument("--max-steps", type=int, default=-1, help="for a quick smoke test, e.g. 10")
    args = ap.parse_args()

    processor = load_processor(args.model_id, max_pixels=args.max_pixels)
    model = load_model(args.model_id, device_map=None)
    model.config.use_cache = False
    model.enable_input_require_grads()  # needed for gradient checkpointing with frozen embeddings

    model = get_peft_model(model, LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
        target_modules=LLM_LORA_TARGETS, task_type="CAUSAL_LM",
    ))
    model.print_trainable_parameters()

    train_ds = load_split("train", args.max_train_samples)
    eval_ds = load_split("validation", args.max_eval_samples)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        weight_decay=0.0,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=5,
        eval_strategy="epoch" if args.max_steps < 0 else "no",
        save_strategy="epoch" if args.max_steps < 0 else "no",
        save_total_limit=2,
        remove_unused_columns=False,
        label_names=["labels"],
        dataloader_num_workers=2,
        report_to="none",
    )
    trainer = Trainer(model=model, args=training_args, train_dataset=train_ds, eval_dataset=eval_ds,
                      data_collator=Collator(processor))
    trainer.train()

    final_dir = os.path.join(args.output_dir, "final")
    model.save_pretrained(final_dir)
    processor.save_pretrained(final_dir)
    with open(os.path.join(args.output_dir, "log_history.json"), "w") as f:
        json.dump(trainer.state.log_history, f, indent=2)
    print("saved adapter to", final_dir)
    if torch.cuda.is_available():
        print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")


if __name__ == "__main__":
    main()
