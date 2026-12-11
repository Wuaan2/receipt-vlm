"""Instruction prompt shared by zero-shot inference, training and the demo.

The schema follows the CORD-v2 `gt_parse` format so results are comparable
with published CORD baselines (e.g. Donut).
"""

PROMPT = """Extract the information from this receipt and return ONLY one JSON object, no explanation.
Use this schema and omit any key that does not appear on the receipt:
{
  "menu": [
    {"nm": "item name", "num": "item code", "unitprice": "unit price", "cnt": "quantity",
     "discountprice": "item discount", "price": "item total price", "itemsubtotal": "item subtotal",
     "sub": [{"nm": "sub-item name", "unitprice": "...", "cnt": "...", "price": "..."}]}
  ],
  "void_menu": [{"nm": "cancelled item", "price": "..."}],
  "sub_total": {"subtotal_price": "...", "discount_price": "...", "service_price": "...",
                "othersvc_price": "...", "tax_price": "...", "etc": "..."},
  "total": {"total_price": "...", "total_etc": "...", "cashprice": "...", "changeprice": "...",
            "creditcardprice": "...", "emoneyprice": "...", "menutype_cnt": "...", "menuqty_cnt": "..."}
}
Copy every text and number exactly as printed on the receipt. All values are strings."""
