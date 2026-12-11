# receipt-vlm

Receipt information extraction with a Vision-Language Model: **Qwen2.5-VL-3B-Instruct** fine-tuned with **LoRA** on **CORD-v2** turns a receipt photo into structured JSON (items, quantities, prices, totals).

> Final project for the *Introduction to Computer Vision* course, topic: Multi-modal Models / Vision-Language Models.

<!-- ![demo](assets/demo.png) -->

## Results (CORD-v2 test set, 100 receipts)

Run the notebook, then paste `assets/results.md` here.

| Model | Field F1 ↑ | Total price acc ↑ | Valid JSON ↑ | CER ↓ |
|---|---|---|---|---|
| Qwen2.5-VL-3B zero-shot | – | – | – | – |
| Qwen2.5-VL-3B + LoRA (ours) | – | – | – | – |

## Method

```
receipt image ──► Vision Encoder (ViT, dynamic resolution, window attention)   [frozen]
                     │ 14×14 patches
                     ▼
                  MLP Merger (2×2 patches → 1 token, project to LLM size)      [frozen]
                     │ visual tokens
prompt (schema) ──►  Qwen2.5 LLM decoder (M-RoPE)  + LoRA adapters             [trained]
                     │
                     ▼
               {"menu": [...], "sub_total": {...}, "total": {...}}
```

- **Data**: [CORD-v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2), 800 / 100 / 100 receipts; target = the `gt_parse` JSON.
- **Training**: LoRA (r=16, α=32) on all attention and MLP projections of the language model; vision tower frozen; loss only on answer tokens; bf16, gradient checkpointing, 3 epochs, lr 1e-4 cosine, effective batch 8. Image size capped at `max_pixels = 1024·28·28` (≤ 1024 visual tokens).
- **Metrics**: field-level micro F1 on flattened (key path, value) pairs, exact total-price accuracy, valid-JSON rate, character error rate.

## Usage

Easiest: open [`notebooks/receipt_vlm_colab.ipynb`](notebooks/receipt_vlm_colab.ipynb) in Colab with an L4 or A100 GPU.

```bash
pip install -r requirements.txt

# zero-shot baseline
python scripts/infer.py --out predictions/zeroshot.jsonl
# LoRA fine-tuning
python scripts/train.py --output-dir outputs/lora
# evaluate fine-tuned model and compare
python scripts/infer.py --adapter outputs/lora/final --out predictions/finetuned.jsonl
python scripts/compare.py predictions/zeroshot_metrics.json predictions/finetuned_metrics.json
python scripts/plot_loss.py outputs/lora/log_history.json assets/loss.png
# demo
python app.py --adapter outputs/lora/final --share
```

## Repository layout

```
receipt_vlm/   prompts.py, data.py, model.py, metrics.py
scripts/       train.py, infer.py, compare.py, plot_loss.py
app.py         Gradio demo (switch between base and fine-tuned model)
notebooks/     end-to-end Colab notebook
tests/         metric unit tests (pytest)
```

## References

- Bai et al., *Qwen2.5-VL Technical Report*, 2025. arXiv:2502.13923
- Park et al., *CORD: A Consolidated Receipt Dataset for Post-OCR Parsing*, NeurIPS Workshop 2019
- Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, ICLR 2022
- Kim et al., *OCR-free Document Understanding Transformer (Donut)*, ECCV 2022
