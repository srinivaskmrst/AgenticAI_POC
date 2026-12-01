"""Tools = what the agents can call.

The data comes from a DATA SOURCE chosen in .env:
    DATA_SOURCE=static  -> static_source.py (sample JSON files, default)
    DATA_SOURCE=live    -> live_source.py   (your real APIs)

The tools add the logic that is the same for both sources (time filters, cancelled flights, maths),
so a live API only has to return raw data.
"""

import os
from datetime import date, timedelta

from dotenv import load_dotenv

from travel_planner import live_source, static_source

load_dotenv()
DATA_SOURCE = os.getenv("DATA_SOURCE", "static").lower()
source = live_source if DATA_SOURCE == "live" else static_source


def trip_dates(start_date: str, days: int) -> tuple[str, str]:
    """First and last day of the trip, as YYYY-MM-DD."""
    end = date.fromisoformat(start_date) + timedelta(days=days - 1)
    return start_date, end.isoformat()


# ---------------------------------------------------------------- tools used by the agents
def get_traveller() -> dict:
    """Traveller profile and travel policy (used by the Planner and Budget agent)."""
    return source.get_traveller()


def get_meetings(city: str, start_date: str, days: int) -> list[dict]:
    """Calendar: the traveller's meetings in that city, per trip day."""
    return sorted(source.get_meetings(city, start_date, days), key=lambda m: (m["day"], m["start"]))


def search_flights(origin: str, destination: str, date: str, arrive_before: str | None = None,
                   depart_after: str | None = None, exclude: list[str] | None = None) -> list[dict]:
    """Flights on the route and date, filtered by time. Cancelled flights are left out."""
    results = []
    for f in source.get_flights(origin, destination, date):
        if f["flight_no"] in (exclude or []):
            continue
        if arrive_before and f["arrives"] > arrive_before:
            continue
        if depart_after and f["departs"] < depart_after:
            continue
        results.append(f)
    return sorted(results, key=lambda f: f["price"])


def search_hotels(city: str, check_in: str, check_out: str) -> list[dict]:
    """Hotels available in the city for those nights."""
    return sorted(source.get_hotels(city, check_in, check_out), key=lambda h: h["km_from_meetings"])


def budget_breakdown(flight_cost: int, hotel_per_night: int, nights: int, days: int) -> dict:
    """Calculator: exact trip cost (the LLM never does the maths)."""
    hotel_cost = hotel_per_night * nights
    allowance = get_traveller()["daily_allowance_inr"] * days
    return {"flights": flight_cost, "hotel": hotel_cost, "food_and_taxis": allowance,
            "total": flight_cost + hotel_cost + allowance}
