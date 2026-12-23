"""What all paid runs on this computer may cost in one day.

The normal limit is written here. The owner can change it on the computer that
runs the studies, until further notice or for one day::

    python scripts/run_study.py --set-daily-limit 130 --only-today

The change is one small file in the data folder. No page of the site writes it.
"""
from __future__ import annotations

from datetime import date
import json
import math
from pathlib import Path

NORMAL_USD = 60.0
_FILE = Path("studies/daily-limit.json")


def read(data: Path, today: date | None = None) -> float:
    """The limit in dollars. A day is a calendar day of this computer."""
    try:
        saved = json.loads((data / _FILE).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return NORMAL_USD
    day = (today or date.today()).isoformat()
    return float(saved["limit_usd"]) if saved["only_on"] in (None, day) else NORMAL_USD


def save(data: Path, limit_usd: float, *, only_on: date | None = None) -> None:
    """Set the limit from now on, or for one date. After that date the normal limit is back."""
    if not math.isfinite(limit_usd) or limit_usd <= 0:
        raise ValueError("the daily limit must be more than 0 dollars")
    path = data / _FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    draft = path.with_suffix(".tmp")
    draft.write_text(json.dumps({"limit_usd": limit_usd,
                                 "only_on": only_on and only_on.isoformat()}) + "\n", encoding="utf-8")
    draft.replace(path)
