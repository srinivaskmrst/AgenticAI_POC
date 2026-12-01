"""LIVE data source: fill in these four functions with real API calls.

Used when DATA_SOURCE=live in .env. Each function must return the SAME shape as static_source.py
(see the JSON files in travel_planner/data/), so no agent code needs to change.
Put API keys in .env and read them with os.getenv(...).

Example APIs you could use:
    flights   -> Amadeus "Flight Offers Search", Skyscanner, or an airline/travel-agency API
    hotels    -> Amadeus Hotel Search, Booking.com, or your company's travel portal
    meetings  -> Google Calendar or Microsoft Outlook (Graph) calendar API
    traveller -> your HR / travel-policy system
"""

import os  # noqa: F401  (you will need it for API keys)


def get_traveller() -> dict:
    """Return: {"home_city": str, "employee_level": str, "daily_allowance_inr": int}"""
    raise NotImplementedError("TODO: call your HR / travel-policy API in live_source.get_traveller()")


def get_meetings(city: str, start_date: str, days: int) -> list[dict]:
    """Calendar events from start_date (YYYY-MM-DD) for `days` days, in this city.

    Return a list of: {"day": 1-based trip day, "city": str, "start": "HH:MM", "end": "HH:MM",
                       "title": str, "place": str}
    Tip: day = (event_date - start_date).days + 1
    """
    raise NotImplementedError("TODO: call your calendar API in live_source.get_meetings()")


def get_flights(origin: str, destination: str, date: str) -> list[dict]:
    """Flights on `date` (YYYY-MM-DD). City names may need converting to airport codes (Bengaluru -> BLR).

    Return a list of: {"flight_no": str, "airline": str, "from": str, "to": str,
                       "departs": "HH:MM", "arrives": "HH:MM", "price": int (rupees)}
    """
    raise NotImplementedError("TODO: call your flight API in live_source.get_flights()")


def get_hotels(city: str, check_in: str, check_out: str) -> list[dict]:
    """Available hotels for the dates (YYYY-MM-DD).

    Return a list of: {"name": str, "city": str, "area": str, "km_from_meetings": float,
                       "rating": float, "price_per_night": int (rupees)}
    """
    raise NotImplementedError("TODO: call your hotel API in live_source.get_hotels()")
