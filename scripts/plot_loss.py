"""Plot train/eval loss from outputs/<run>/log_history.json.

python scripts/plot_loss.py outputs/lora/log_history.json assets/loss.png
"""
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

src = sys.argv[1]
dst = sys.argv[2] if len(sys.argv) > 2 else "assets/loss.png"
logs = json.load(open(src))
train = [(r["step"], r["loss"]) for r in logs if "loss" in r]
evals = [(r["step"], r["eval_loss"]) for r in logs if "eval_loss" in r]

fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
if train:
    ax.plot(*zip(*train), label="train loss", color="#2a6fdb")
if evals:
    ax.plot(*zip(*evals), "o-", label="validation loss", color="#e07a1f")
ax.set_xlabel("step")
ax.set_ylabel("loss")
ax.set_title("LoRA fine-tuning of Qwen2.5-VL-3B on CORD-v2")
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(dst)
print("saved", dst)
