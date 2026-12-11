"""Gradio demo: upload a receipt image, get structured JSON.

python app.py --adapter outputs/lora/final [--share]
Without --adapter only the zero-shot base model is available.
"""
import argparse
import json

import gradio as gr
import pandas as pd

from receipt_vlm.metrics import parse_json_output
from receipt_vlm.model import DEFAULT_MODEL_ID, generate, load_model, load_processor
from receipt_vlm.prompts import PROMPT

BASE, TUNED = "Base model (zero-shot)", "Fine-tuned (LoRA)"


def items_table(obj) -> pd.DataFrame:
    menu = (obj or {}).get("menu", [])
    if isinstance(menu, dict):
        menu = [menu]
    rows = [{k: it.get(k, "") for k in ("nm", "cnt", "unitprice", "price")} for it in menu if isinstance(it, dict)]
    return pd.DataFrame(rows, columns=["nm", "cnt", "unitprice", "price"]).rename(
        columns={"nm": "Item", "cnt": "Qty", "unitprice": "Unit price", "price": "Price"})


def build_app(model, processor, has_adapter: bool):
    def run(image, choice):
        if image is None:
            return {}, pd.DataFrame(), "", "Please upload an image."
        if has_adapter and choice == BASE:
            with model.disable_adapter():
                raw = generate(model, processor, [image], PROMPT)[0]
        else:
            raw = generate(model, processor, [image], PROMPT)[0]
        obj = parse_json_output(raw)
        total = ((obj or {}).get("total") or {})
        total = total.get("total_price", "") if isinstance(total, dict) else ""
        status = f"Total: {total}" if obj else "Model output is not valid JSON (see raw output)."
        return obj or {}, items_table(obj), raw, status

    choices = [TUNED, BASE] if has_adapter else [BASE]
    with gr.Blocks(title="receipt-vlm") as demo:
        gr.Markdown("# receipt-vlm\nReceipt information extraction with **Qwen2.5-VL** (LoRA fine-tuned on CORD-v2).")
        with gr.Row():
            with gr.Column():
                image = gr.Image(type="pil", label="Receipt image")
                choice = gr.Radio(choices, value=choices[0], label="Model")
                btn = gr.Button("Extract", variant="primary")
            with gr.Column():
                status = gr.Markdown()
                table = gr.Dataframe(label="Items")
                js = gr.JSON(label="Structured output")
                raw = gr.Textbox(label="Raw model output", lines=6)
        btn.click(run, [image, choice], [js, table, raw, status])
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--share", action="store_true")
    args = ap.parse_args()
    processor = load_processor(args.model_id)
    model = load_model(args.model_id, adapter=args.adapter)
    build_app(model, processor, bool(args.adapter)).launch(share=args.share)
