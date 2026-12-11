"""Evaluation metrics for receipt parsing.

- json_valid: share of outputs that parse as JSON.
- field F1 (micro): the JSON tree is flattened into (key path, value) pairs,
  list indices are ignored (same idea as the field-level F1 used for CORD).
- total_acc: exact match of total.total_price after keeping only digits.
- CER: character error rate between canonical JSON strings.
"""
import json
import re
from collections import Counter, defaultdict


def parse_json_output(text: str):
    """Extract the first JSON object from a model output. Returns None on failure."""
    if text is None:
        return None
    text = re.sub(r"```(?:json)?", "", text).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        obj = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def normalize_value(value) -> str:
    return " ".join(str(value).split())


def flatten(obj, prefix: str = "") -> list[tuple[str, str]]:
    pairs = []
    if isinstance(obj, dict):
        for key, val in obj.items():
            pairs += flatten(val, f"{prefix}.{key}" if prefix else str(key))
    elif isinstance(obj, list):
        for val in obj:
            pairs += flatten(val, prefix)
    elif obj is not None:
        val = normalize_value(obj)
        if val:
            pairs.append((prefix, val))
    return pairs


def get_path(obj, path: str):
    for key in path.split("."):
        if isinstance(obj, list):
            obj = obj[0] if obj else None
        if not isinstance(obj, dict):
            return None
        obj = obj.get(key)
    return obj


def digits(value) -> str:
    return re.sub(r"\D", "", str(value)) if value is not None else ""


def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def canonical(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True)


def evaluate(records: list[dict]) -> dict:
    """records: [{"prediction": raw model text, "ground_truth": dict}, ...]"""
    tp = n_pred = n_gt = 0
    per_field = defaultdict(lambda: [0, 0, 0])  # tp, pred, gt
    valid = total_hit = total_n = 0
    cer_sum = 0.0

    for rec in records:
        gt = rec["ground_truth"]
        pred = parse_json_output(rec["prediction"])
        valid += pred is not None

        gt_pairs = Counter(flatten(gt))
        pred_pairs = Counter(flatten(pred)) if pred else Counter()
        hits = gt_pairs & pred_pairs
        tp += sum(hits.values())
        n_pred += sum(pred_pairs.values())
        n_gt += sum(gt_pairs.values())
        for (key, _), c in hits.items():
            per_field[key][0] += c
        for (key, _), c in pred_pairs.items():
            per_field[key][1] += c
        for (key, _), c in gt_pairs.items():
            per_field[key][2] += c

        gt_total = get_path(gt, "total.total_price")
        if gt_total is not None:
            total_n += 1
            pred_total = get_path(pred, "total.total_price") if pred else None
            total_hit += bool(digits(gt_total)) and digits(gt_total) == digits(pred_total)

        gt_str = canonical(gt)
        pred_str = canonical(pred) if pred is not None else (rec["prediction"] or "")
        cer_sum += levenshtein(pred_str, gt_str) / max(len(gt_str), 1)

    def f1(t, p, g):
        prec = t / p if p else 0.0
        rec_ = t / g if g else 0.0
        return prec, rec_, (2 * prec * rec_ / (prec + rec_) if prec + rec_ else 0.0)

    precision, recall, f1_score = f1(tp, n_pred, n_gt)
    n = max(len(records), 1)
    return {
        "n": len(records),
        "json_valid": valid / n,
        "field_precision": precision,
        "field_recall": recall,
        "field_f1": f1_score,
        "total_acc": total_hit / total_n if total_n else 0.0,
        "cer": cer_sum / n,
        "per_field_f1": {
            k: round(f1(*v)[2], 4) for k, v in sorted(per_field.items(), key=lambda kv: -kv[1][2])
        },
    }
