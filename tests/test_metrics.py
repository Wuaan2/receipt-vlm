import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from receipt_vlm.metrics import evaluate, flatten, parse_json_output

GT = {"menu": [{"nm": "Ice Tea", "cnt": "2", "price": "20,000"}, {"nm": "Rice", "cnt": "1", "price": "15,000"}],
      "total": {"total_price": "35,000"}}


def test_parse_fenced():
    assert parse_json_output('Here:\n```json\n{"a": "1"}\n```') == {"a": "1"}
    assert parse_json_output("no json") is None
    assert parse_json_output('{"a": ') is None


def test_flatten_ignores_list_index_and_single_dict_menu():
    assert flatten({"menu": {"nm": "A"}}) == flatten({"menu": [{"nm": "A"}]}) == [("menu.nm", "A")]


def test_perfect_prediction():
    import json
    m = evaluate([{"prediction": json.dumps(GT), "ground_truth": GT}])
    assert m["field_f1"] == 1.0 and m["total_acc"] == 1.0 and m["json_valid"] == 1.0 and m["cer"] == 0.0


def test_partial_prediction():
    pred = '{"menu": [{"nm": "Ice Tea", "cnt": "2", "price": "20.000"}], "total": {"total_price": "35.000"}}'
    m = evaluate([{"prediction": pred, "ground_truth": GT}])
    # 2 of 4 predicted pairs correct, 7 gt pairs
    assert abs(m["field_precision"] - 2 / 4) < 1e-9
    assert abs(m["field_recall"] - 2 / 7) < 1e-9
    assert m["total_acc"] == 1.0  # digits-only comparison


def test_invalid_json():
    m = evaluate([{"prediction": "sorry", "ground_truth": GT}])
    assert m["json_valid"] == 0.0 and m["field_f1"] == 0.0
