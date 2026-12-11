"""Loading Qwen2.5-VL (+ optional LoRA adapter) and running generation."""
import torch

DEFAULT_MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"

# Qwen2.5-VL turns every 28x28 pixel block into one visual token (14x14 patches,
# 2x2 merged by the MLP merger), so max_pixels bounds the number of image tokens.
MIN_PIXELS = 256 * 28 * 28
MAX_PIXELS = 1024 * 28 * 28

# LoRA on the language model's linear layers only; the vision tower stays frozen.
# Regex is matched against full module names and works for both old
# ("model.layers..", "visual.blocks..") and new ("model.language_model..",
# "model.visual..") transformers module layouts.
LLM_LORA_TARGETS = r"^(?!.*visual).*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"


def load_processor(model_id=DEFAULT_MODEL_ID, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS):
    from transformers import AutoProcessor

    return AutoProcessor.from_pretrained(model_id, min_pixels=min_pixels, max_pixels=max_pixels)


def load_model(model_id=DEFAULT_MODEL_ID, adapter=None, device_map="auto", attn="sdpa"):
    from transformers import Qwen2_5_VLForConditionalGeneration

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, device_map=device_map, attn_implementation=attn
    )
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return model


def build_messages(prompt: str, answer: str | None = None) -> list[dict]:
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    if answer is not None:
        messages.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
    return messages


@torch.no_grad()
def generate(model, processor, images, prompt, max_new_tokens=1024) -> list[str]:
    processor.tokenizer.padding_side = "left"
    text = processor.apply_chat_template(build_messages(prompt), tokenize=False, add_generation_prompt=True)
    images = [img.convert("RGB") for img in images]
    inputs = processor(text=[text] * len(images), images=images, padding=True, return_tensors="pt")
    inputs = inputs.to(model.device)
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    out = out[:, inputs["input_ids"].shape[1] :]
    return processor.batch_decode(out, skip_special_tokens=True)
