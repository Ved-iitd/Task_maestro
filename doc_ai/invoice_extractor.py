"""
Document AI — Invoice & Complex Table Extractor (`doc_ai/invoice_extractor.py`):
  1. Strict Pydantic schemas (`LineItem`, `Invoice`)
  2. Deterministic math validation (`@model_validator`) to catch LLM arithmetic hallucinations
  3. Supports both Layout-Parsed Markdown (`Docling` / text) and Multimodal Vision (`image_url` base64)
"""

from __future__ import annotations

import base64
import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field, model_validator

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


class LineItem(BaseModel):
    description: str = Field(description="Item or service name")
    qty: float = Field(gt=0, description="Quantity")
    unit_price: float = Field(ge=0, description="Price per unit")
    line_total: float = Field(ge=0, description="Line total (must equal qty * unit_price)")

    @model_validator(mode="after")
    def verify_line_math(self) -> "LineItem":
        expected = round(self.qty * self.unit_price, 2)
        if abs(self.line_total - expected) > 0.05:
            raise ValueError(
                f"LineItem math mismatch for '{self.description}': "
                f"{self.qty} * {self.unit_price} = {expected}, but got {self.line_total}"
            )
        return self


class Invoice(BaseModel):
    vendor_name: str = Field(description="Vendor or supplier company name")
    invoice_number: str = Field(description="Invoice ID / number")
    invoice_date: Optional[str] = Field(default=None, description="Date on invoice")
    currency: str = Field(default="INR", description="Currency code, e.g. INR, USD")
    line_items: list[LineItem] = Field(min_length=1, description="Extracted line items")
    tax_amount: float = Field(default=0.0, ge=0, description="Total tax / GST amount")
    grand_total: float = Field(ge=0, description="Final payable total")

    @model_validator(mode="after")
    def verify_invoice_totals(self) -> "Invoice":
        subtotal = round(sum(item.line_total for item in self.line_items), 2)
        expected_total = round(subtotal + self.tax_amount, 2)
        if abs(self.grand_total - expected_total) > 0.10:
            raise ValueError(
                f"Invoice grand_total mismatch: subtotal ({subtotal}) + tax ({self.tax_amount}) "
                f"= {expected_total}, but got {self.grand_total}"
            )
        return self


def _get_llm(vision: bool = False) -> ChatOpenAI:
    api_key = os.environ.get("OPENAI_API_KEY") or os.environ.get("GROQ_API_KEY")
    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.groq.com/openai/v1")
    model = (
        os.environ.get("VISION_MODEL", "meta-llama/llama-4-scout-17b-16e-instruct")
        if vision
        else os.environ.get("DEFAULT_MODEL", "qwen/qwen3.8-27b")
    )
    return ChatOpenAI(
        model=model,
        api_key=api_key,
        base_url=base_url,
        temperature=0,
        max_tokens=512,
        max_retries=3,
    )


EXTRACTION_PROMPT = (
    "You are an enterprise Document AI invoice extractor. "
    "Extract the exact vendor, invoice number, date, line items, tax, and grand total. "
    "Never guess or invent numbers."
)


def extract_invoice_from_text(doc_text: str) -> Invoice:
    """Extract & mathematically validate an Invoice from Docling Markdown or OCR text."""
    llm = _get_llm(vision=False).with_structured_output(Invoice, method="function_calling")
    return llm.invoke(
        [
            SystemMessage(content=EXTRACTION_PROMPT),
            HumanMessage(content=f"Extract structured invoice data:\n\n{doc_text}"),
        ]
    )


def extract_invoice_from_image(image_path: str | Path) -> Invoice:
    """Extract & mathematically validate an Invoice directly from a scanned PNG/JPG page."""
    path = Path(image_path)
    b64 = base64.b64encode(path.read_bytes()).decode("utf-8")
    mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"

    llm = _get_llm(vision=True).with_structured_output(Invoice, method="function_calling")
    return llm.invoke(
        [
            SystemMessage(content=EXTRACTION_PROMPT),
            HumanMessage(
                content=[
                    {"type": "text", "text": "Extract all invoice fields and line items from this scan:"},
                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                ]
            ),
        ]
    )
