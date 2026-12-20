"""
Verify Document AI Invoice Extractor (`doc_ai/test_invoice_extractor.py`):
  1. Valid invoice passes Pydantic math validation
  2. Hallucinated line-item math (`3 * 100 != 350`) is caught & rejected deterministically
  3. Hallucinated grand total is caught & rejected deterministically

Run:
    /Users/vedantbardale1000/langchain-academy/lc-academy-env/bin/python /Users/vedantbardale1000/langchain-academy/doc_ai/test_invoice_extractor.py
"""

from pydantic import ValidationError
from invoice_extractor import Invoice, LineItem


def main() -> None:
    # 1. Valid invoice passes
    inv = Invoice(
        vendor_name="CloudHost India Pvt Ltd",
        invoice_number="INV-2026-089",
        invoice_date="2026-12-15",
        currency="INR",
        line_items=[
            LineItem(description="GPU Node A10", qty=2, unit_price=15000.0, line_total=30000.0),
            LineItem(description="NVMe Storage 2TB", qty=1, unit_price=5000.0, line_total=5000.0),
        ],
        tax_amount=6300.0,
        grand_total=41300.0,
    )
    print("1. Valid Invoice passed:", inv.invoice_number, inv.grand_total)

    # 2. Catch LLM line-item math hallucination (3 * 100 = 300, NOT 350)
    try:
        LineItem(description="API Credits", qty=3, unit_price=100.0, line_total=350.0)
        raise AssertionError("Should have rejected bad line_total!")
    except ValidationError as exc:
        print("2. Caught LineItem math hallucination:", exc.errors()[0]["msg"])

    # 3. Catch LLM grand_total hallucination
    try:
        Invoice(
            vendor_name="Acme",
            invoice_number="INV-2",
            line_items=[LineItem(description="Item A", qty=2, unit_price=500.0, line_total=1000.0)],
            tax_amount=180.0,
            grand_total=1500.0,  # Should be 1180.0!
        )
        raise AssertionError("Should have rejected bad grand_total!")
    except ValidationError as exc:
        print("3. Caught Invoice grand_total hallucination:", exc.errors()[0]["msg"])

    print("\n✅ ALL DOCUMENT AI MATH & SCHEMA CHECKS PASSED!")


if __name__ == "__main__":
    main()
