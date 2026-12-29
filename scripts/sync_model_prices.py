"""Refresh the static judge picker's rates with python -m scripts.sync_model_prices."""
from __future__ import annotations

import json
from pathlib import Path

from pipeline.providers import pricing as rates
from pipeline.providers.registry import MODEL_REGISTRY

PICKER = Path(__file__).resolve().parents[1] / "web" / "run-trigger.js"
BEGIN = "  // BEGIN generated rates (python -m scripts.sync_model_prices)"
END = "  // END generated rates"


def _js_table(name: str, rates_by_id: dict) -> str:
    rows = [f"    {json.dumps(k)}: {json.dumps(v)}" for k, v in sorted(rates_by_id.items())]
    return f"  const {name} = {{\n" + ",\n".join(rows) + "\n  };"


def _short_rates(day: str) -> dict[str, dict[str, float]]:
    """The rates of the models that the repository names. A computer can have others in a private file."""
    _, snapshot = rates.pricing_snapshot(day)
    return {
        model: {"input": rate["input_per_mtok"], "output": rate["output_per_mtok"]}
        for model, rate in snapshot.items() if not MODEL_REGISTRY[model].private
    }


def generated_rates() -> str:
    base = _short_rates(rates.REVIEW_DATE)
    future = _short_rates(rates.FLASH_CHANGE_DATE)
    changes = {key: pair for key, pair in future.items() if base[key] != pair}
    long_rates = {
        key: {"limit": limit, "input": input_rate, "output": output_rate}
        for key, (limit, input_rate, output_rate) in rates.LONG_RATES.items()
    }
    return "\n".join([
        BEGIN,
        f"  const REVIEW_DATE = '{rates.REVIEW_DATE}';",
        f"  const FLASH_CHANGE_DATE = '{rates.FLASH_CHANGE_DATE}';",
        _js_table("PRICING_PER_MTOK", base),
        _js_table("SCHEDULED_PRICES", changes),
        _js_table("LONG_RATES", long_rates),
        END,
    ])


def updated_picker(text: str) -> str:
    before, after = text.split(BEGIN)
    _, after = after.split(END)
    return before + generated_rates() + after


if __name__ == "__main__":
    text = PICKER.read_text(encoding="utf-8")
    updated = updated_picker(text)
    if updated != text:
        PICKER.write_text(updated, encoding="utf-8")
