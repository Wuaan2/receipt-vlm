"""Compare metrics files side by side and write a Markdown table.

python scripts/compare.py predictions/zeroshot_metrics.json predictions/finetuned_metrics.json
"""
import json
import os
import sys

COLS = [("field_f1", "Field F1 ↑"), ("field_precision", "Precision ↑"), ("field_recall", "Recall ↑"),
        ("total_acc", "Total price acc ↑"), ("json_valid", "Valid JSON ↑"), ("cer", "CER ↓"),
        ("seconds_per_image", "s / image")]

rows = []
for path in sys.argv[1:]:
    m = json.load(open(path, encoding="utf-8"))
    name = os.path.basename(path).replace("_metrics.json", "")
    rows.append("| " + name + " | " + " | ".join(
        f"{m[k]:.3f}" if k in m else "-" for k, _ in COLS) + " |")

table = "| Model | " + " | ".join(c for _, c in COLS) + " |\n|" + "---|" * (len(COLS) + 1) + "\n" + "\n".join(rows)
print(table)
os.makedirs("assets", exist_ok=True)
open("assets/results.md", "w", encoding="utf-8").write(table + "\n")
