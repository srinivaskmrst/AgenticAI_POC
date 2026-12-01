"""STATIC data source: reads sample data from the JSON files in travel_planner/data/.

Used when DATA_SOURCE=static (the default). Dates are ignored: the sample schedule is the same every day.
live_source.py has the SAME four functions, returning the SAME shapes, so the agents don't notice the switch.
"""

import json
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"


def _load(name: str):
    return json.loads((DATA_DIR / f"{name}.json").read_text(encoding="utf-8"))


def get_traveller() -> dict:
    return _load("traveller")


def get_meetings(city: str, start_date: str, days: int) -> list[dict]:
    return [m for m in _load("meetings") if m["city"].lower() == city.lower() and m["day"] <= days]


def get_flights(origin: str, destination: str, date: str) -> list[dict]:
    return [f for f in _load("flights")
            if f["from"].lower() == origin.lower() and f["to"].lower() == destination.lower()]


def get_hotels(city: str, check_in: str, check_out: str) -> list[dict]:
    return [h for h in _load("hotels") if h["city"].lower() == city.lower()]
